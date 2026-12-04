// BladeVision 2.0 motion firmware (ESP-IDF 6.0, ESP32 DevKit V1)
//
// The ESP32 runs its own Wi-Fi network and answers plain HTTP GET requests at
// http://192.168.4.1, which is what main_code/main3.py talks to:
//
//   /x  /y  /z  /r ?steps=N&dir=0|1   queue N step pulses on that axis
//   /speed?us=N                       step half-period in microseconds
//                                     (one pulse = 2 x N us; 1000 us = 500 Hz)
//   /stop                             stop every axis and clear all queues
//   /ping                             reply "PONG ..."
//   /status                           pulses still to go: "X=0 Y=120 Z=0 R=0 "
//
// A move is queued and the reply comes back at once; it does not wait for the
// move to finish (main3.py detects completion with the camera). Moves on one
// axis run one after another in the order received; different axes run at the
// same time. `dir` is written to the DIR pin as is: any direction inversion is
// done in main3.py (X_DIR_INVERT, Y_DIR).
//
// Step pulses come from one hardware timer interrupt that fires every
// half-period and toggles the STEP pin of every busy axis, so all axes share the
// speed set by /speed.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"

// ─── Configuration: CHECK THESE AGAINST THE RIG'S WIRING ─────────────────────

#define AP_SSID      "BladeVision"
#define AP_PASS      "bladevision2"   // 8+ characters (WPA2)
#define AP_CHANNEL   6

typedef struct {
    char name;          // axis letter used in the URL and in /status
    gpio_num_t step;    // STEP / PUL input of the driver
    gpio_num_t dir;     // DIR input of the driver
} axis_pins_t;

// X, Y, Z: MKS SERVO42D (3,200 pulses/rev). R: TB6600 (1,600 pulses/rev).
// X uses the same pins as the esp32_stepper test program.
static const axis_pins_t PINS[] = {
    {'X', GPIO_NUM_25, GPIO_NUM_26},
    {'Y', GPIO_NUM_32, GPIO_NUM_33},
    {'Z', GPIO_NUM_18, GPIO_NUM_19},
    {'R', GPIO_NUM_22, GPIO_NUM_23},
};

#define EN_PIN          GPIO_NUM_27   // shared enable, GPIO_NUM_NC if not wired
#define EN_ACTIVE_LEVEL 0             // EN low = motors on (as in esp32_stepper)
#define LED_PIN         GPIO_NUM_2    // onboard LED: on while any axis moves

#define HALF_US_DEFAULT 1000          // matches SWEEP_SPEED_US_DEFAULT in main3.py
#define HALF_US_MIN     50            // main3.py never sends less than 50
#define HALF_US_MAX     100000
#define MAX_STEPS       10000000      // per command
#define QUEUE_LEN       16            // queued moves per axis

// ─────────────────────────────────────────────────────────────────────────────

#define N_AXES (sizeof(PINS) / sizeof(PINS[0]))

static const char *TAG = "motors";

typedef struct {
    int32_t steps;
    uint8_t dir;
} move_t;

typedef struct {
    const axis_pins_t *pins;
    move_t queue[QUEUE_LEN];
    uint8_t head, count;
    bool active;        // a move is being pulsed out
    bool step_high;     // current STEP pin level
    int32_t left;       // pulses left in the active move
    int64_t pending;    // pulses left in the active move plus the queue
} axis_t;

static axis_t s_axes[N_AXES];
static portMUX_TYPE s_lock = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t s_half_us = HALF_US_DEFAULT;
static uint32_t s_timer_half_us = HALF_US_DEFAULT;   // used only in the ISR

// ─── Step generation (timer interrupt) ───────────────────────────────────────

static bool on_tick(gptimer_handle_t timer, const gptimer_alarm_event_data_t *ev, void *ctx)
{
    bool any_busy = false;

    portENTER_CRITICAL_ISR(&s_lock);
    for (int i = 0; i < N_AXES; i++) {
        axis_t *a = &s_axes[i];
        if (!a->active) {
            if (a->count == 0) continue;
            move_t m = a->queue[a->head];
            a->head = (a->head + 1) % QUEUE_LEN;
            a->count--;
            gpio_set_level(a->pins->dir, m.dir);
            a->left = m.steps;
            a->active = true;
            any_busy = true;
            continue;                   // first STEP edge one half-period after DIR
        }
        any_busy = true;
        a->step_high = !a->step_high;
        gpio_set_level(a->pins->step, a->step_high);
        if (!a->step_high) {            // falling edge: one pulse finished
            a->left--;
            a->pending--;
            if (a->left <= 0) a->active = false;
        }
    }
    portEXIT_CRITICAL_ISR(&s_lock);

    gpio_set_level(LED_PIN, any_busy);

    // Apply a new speed here, right after the counter has reloaded to 0.
    uint32_t want = s_half_us;
    if (want != s_timer_half_us) {
        gptimer_alarm_config_t alarm = {
            .alarm_count = want,
            .reload_count = 0,
            .flags.auto_reload_on_alarm = true,
        };
        gptimer_set_alarm_action(timer, &alarm);
        s_timer_half_us = want;
    }
    return false;
}

static void motion_init_task(void *arg)
{
    // Runs on core 1, so the timer interrupt is allocated there, away from Wi-Fi.
    gptimer_handle_t timer = NULL;
    gptimer_config_t cfg = {
        .clk_src = GPTIMER_CLK_SRC_DEFAULT,
        .direction = GPTIMER_COUNT_UP,
        .resolution_hz = 1000000,       // 1 tick = 1 us
    };
    ESP_ERROR_CHECK(gptimer_new_timer(&cfg, &timer));
    gptimer_event_callbacks_t cbs = {.on_alarm = on_tick};
    ESP_ERROR_CHECK(gptimer_register_event_callbacks(timer, &cbs, NULL));
    ESP_ERROR_CHECK(gptimer_enable(timer));
    gptimer_alarm_config_t alarm = {
        .alarm_count = s_timer_half_us,
        .reload_count = 0,
        .flags.auto_reload_on_alarm = true,
    };
    ESP_ERROR_CHECK(gptimer_set_alarm_action(timer, &alarm));
    ESP_ERROR_CHECK(gptimer_start(timer));
    ESP_LOGI(TAG, "step timer running on core %d", xPortGetCoreID());
    vTaskDelete(NULL);
}

static void gpio_init_all(void)
{
    uint64_t mask = 1ULL << LED_PIN;
    for (int i = 0; i < N_AXES; i++) {
        mask |= (1ULL << PINS[i].step) | (1ULL << PINS[i].dir);
        s_axes[i].pins = &PINS[i];
    }
    if (EN_PIN != GPIO_NUM_NC) mask |= 1ULL << EN_PIN;
    gpio_config_t io = {.pin_bit_mask = mask, .mode = GPIO_MODE_OUTPUT};
    ESP_ERROR_CHECK(gpio_config(&io));
    for (int i = 0; i < N_AXES; i++) {
        gpio_set_level(PINS[i].step, 0);
        gpio_set_level(PINS[i].dir, 0);
    }
    gpio_set_level(LED_PIN, 0);
    if (EN_PIN != GPIO_NUM_NC) gpio_set_level(EN_PIN, EN_ACTIVE_LEVEL);
}

// ─── HTTP handlers ───────────────────────────────────────────────────────────

static esp_err_t reply(httpd_req_t *req, const char *status, const char *text)
{
    httpd_resp_set_type(req, "text/plain");
    if (status) httpd_resp_set_status(req, status);
    return httpd_resp_sendstr(req, text);
}

// Reads an integer query parameter; false if missing or not a number.
static bool query_int(httpd_req_t *req, const char *key, long *out)
{
    char query[96], val[24], *end;
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) return false;
    if (httpd_query_key_value(query, key, val, sizeof(val)) != ESP_OK) return false;
    long v = strtol(val, &end, 10);
    if (end == val || *end != '\0') return false;
    *out = v;
    return true;
}

static esp_err_t move_handler(httpd_req_t *req)
{
    axis_t *a = (axis_t *)req->user_ctx;
    long steps, dir;
    char msg[96];

    if (!query_int(req, "steps", &steps) || steps < 0 || steps > MAX_STEPS)
        return reply(req, "400 Bad Request", "ERR steps must be 0..10000000");
    if (!query_int(req, "dir", &dir) || (dir != 0 && dir != 1))
        return reply(req, "400 Bad Request", "ERR dir must be 0 or 1");
    if (steps == 0)
        return reply(req, NULL, "OK 0 steps");

    bool queued = false;
    int64_t pending = 0;
    portENTER_CRITICAL(&s_lock);
    if (a->count < QUEUE_LEN) {
        a->queue[(a->head + a->count) % QUEUE_LEN] = (move_t){(int32_t)steps, (uint8_t)dir};
        a->count++;
        a->pending += steps;
        queued = true;
    }
    pending = a->pending;
    portEXIT_CRITICAL(&s_lock);

    if (!queued) return reply(req, "503 Service Unavailable", "ERR queue full");
    snprintf(msg, sizeof(msg), "OK %c steps=%ld dir=%ld pending=%lld",
             a->pins->name, steps, dir, (long long)pending);
    return reply(req, NULL, msg);
}

static esp_err_t speed_handler(httpd_req_t *req)
{
    long us;
    char msg[48];
    if (!query_int(req, "us", &us) || us < HALF_US_MIN || us > HALF_US_MAX)
        return reply(req, "400 Bad Request", "ERR us must be 50..100000");
    s_half_us = (uint32_t)us;
    snprintf(msg, sizeof(msg), "OK speed us=%ld", us);
    return reply(req, NULL, msg);
}

static esp_err_t stop_handler(httpd_req_t *req)
{
    portENTER_CRITICAL(&s_lock);
    for (int i = 0; i < N_AXES; i++) {
        axis_t *a = &s_axes[i];
        a->count = 0;
        a->active = false;
        a->left = 0;
        a->pending = 0;
        a->step_high = false;
        gpio_set_level(a->pins->step, 0);
    }
    portEXIT_CRITICAL(&s_lock);
    return reply(req, NULL, "OK stopped");
}

static esp_err_t ping_handler(httpd_req_t *req)
{
    return reply(req, NULL, "PONG bladevision-motors 1.0");
}

static esp_err_t status_handler(httpd_req_t *req)
{
    char msg[128];
    int n = 0;
    portENTER_CRITICAL(&s_lock);
    int64_t pending[N_AXES];
    for (int i = 0; i < N_AXES; i++) pending[i] = s_axes[i].pending;
    portEXIT_CRITICAL(&s_lock);
    for (int i = 0; i < N_AXES; i++)
        n += snprintf(msg + n, sizeof(msg) - n, "%c=%lld ", PINS[i].name, (long long)pending[i]);
    snprintf(msg + n, sizeof(msg) - n, "us=%lu", (unsigned long)s_half_us);
    return reply(req, NULL, msg);
}

static esp_err_t root_handler(httpd_req_t *req)
{
    return reply(req, NULL,
                 "BladeVision motion firmware\n"
                 "/x /y /z /r ?steps=N&dir=0|1\n"
                 "/speed?us=N  (step half-period, 50..100000)\n"
                 "/stop  /ping  /status\n");
}

static void http_start(void)
{
    httpd_handle_t server = NULL;
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.max_uri_handlers = 12;
    cfg.core_id = 0;
    ESP_ERROR_CHECK(httpd_start(&server, &cfg));

    static char uris[N_AXES][3];
    for (int i = 0; i < N_AXES; i++) {
        uris[i][0] = '/';
        uris[i][1] = (char)(PINS[i].name - 'A' + 'a');
        uris[i][2] = '\0';
        httpd_uri_t u = {.uri = uris[i], .method = HTTP_GET,
                         .handler = move_handler, .user_ctx = &s_axes[i]};
        ESP_ERROR_CHECK(httpd_register_uri_handler(server, &u));
    }
    const httpd_uri_t fixed[] = {
        {.uri = "/speed",  .method = HTTP_GET, .handler = speed_handler},
        {.uri = "/stop",   .method = HTTP_GET, .handler = stop_handler},
        {.uri = "/ping",   .method = HTTP_GET, .handler = ping_handler},
        {.uri = "/status", .method = HTTP_GET, .handler = status_handler},
        {.uri = "/",       .method = HTTP_GET, .handler = root_handler},
    };
    for (int i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++)
        ESP_ERROR_CHECK(httpd_register_uri_handler(server, &fixed[i]));
}

// ─── Wi-Fi access point ──────────────────────────────────────────────────────

static void wifi_start_ap(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();      // 192.168.4.1, DHCP server on

    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));

    wifi_config_t ap = {
        .ap = {
            .ssid = AP_SSID,
            .ssid_len = sizeof(AP_SSID) - 1,
            .password = AP_PASS,
            .channel = AP_CHANNEL,
            .max_connection = 2,
            .authmode = WIFI_AUTH_WPA2_PSK,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_LOGI(TAG, "Wi-Fi \"%s\" up at 192.168.4.1", AP_SSID);
}

void app_main(void)
{
    gpio_init_all();
    xTaskCreatePinnedToCore(motion_init_task, "motion_init", 4096, NULL, 10, NULL, 1);
    wifi_start_ap();
    http_start();
    ESP_LOGI(TAG, "ready");
}
