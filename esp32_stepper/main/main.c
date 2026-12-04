// Stepper/servo test: 800 Hz step pulses = 800 pulses/s = 90 deg per second
// (MStep 16 -> 3200 pulses/rev, so 800 pulses = 90 deg). Direction flips every 1 s.
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#define STP_PIN 25
#define DIR_PIN 26
#define EN_PIN  27
#define LED_PIN 2      // onboard LED (GPIO2 on most ESP32 devkits)

#define STEP_HZ 800

void app_main(void)
{
    // DIR and EN as plain outputs
    gpio_config_t io = {
        .pin_bit_mask = (1ULL << DIR_PIN) | (1ULL << EN_PIN) | (1ULL << LED_PIN),
        .mode = GPIO_MODE_OUTPUT,
    };
    gpio_config(&io);
    gpio_set_level(EN_PIN, 0);   // En = L -> motor on
    gpio_set_level(DIR_PIN, 0);

    // 800 Hz, 50% duty square wave on STP via LEDC
    ledc_timer_config_t timer = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .timer_num = LEDC_TIMER_0,
        .duty_resolution = LEDC_TIMER_10_BIT,
        .freq_hz = STEP_HZ,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ledc_timer_config(&timer);

    ledc_channel_config_t ch = {
        .gpio_num = STP_PIN,
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = LEDC_CHANNEL_0,
        .timer_sel = LEDC_TIMER_0,
        .duty = 512,             // 50% of 1024
        .hpoint = 0,
    };
    ledc_channel_config(&ch);

    ESP_LOGI("stepper", "started: STP=%d DIR=%d EN=%d LED=%d, %d Hz", STP_PIN, DIR_PIN, EN_PIN, LED_PIN, STEP_HZ);

    // LED blinks at 2 Hz (toggle every 250 ms); direction flips every 1 s (every 4 ticks)
    int dir = 0, led = 0, tick = 0;
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(250));
        led = !led;
        gpio_set_level(LED_PIN, led);
        if (++tick % 4 == 0) {
            dir = !dir;
            gpio_set_level(DIR_PIN, dir);      // reverse
        }
    }
}
