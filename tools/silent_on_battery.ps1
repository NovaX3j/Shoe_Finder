# Runs every time the charger is plugged in or unplugged (Windows "Power source change" event 105).
# On battery  -> ASUS "silent" power plan (quiet, saves battery).
# Plugged in  -> ASUS "Turbo" power plan (full CPU/GPU power).
# Installed as the scheduled task "Cleat Sheet - silent on battery".
# Remove it with:  Unregister-ScheduledTask -TaskName "Cleat Sheet - silent on battery" -Confirm:$false
$SILENT = "64a64f24-65b9-4b56-befd-5ec1eaced9b3"
$TURBO  = "6fecc5ae-f350-48a5-b669-b472cb895ccf"
Start-Sleep -Seconds 2   # let Windows finish switching power source
$online = (Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus | Select-Object -First 1).PowerOnline
if ($online) {
    powercfg /setactive $TURBO
} else {
    powercfg /setactive $SILENT
}
