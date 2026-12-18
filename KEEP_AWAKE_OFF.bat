@echo off
rem Restores the power settings recorded on 2026-12-16 before KEEP_AWAKE_ON.bat (Balanced scheme).
rem Battery: sleep after 3 h, hibernate never, lid close = sleep, screen off after 3 h.
rem Charger: sleep never, hibernate never, lid close = do nothing, screen never off.
powercfg /setdcvalueindex SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 10800
powercfg /setdcvalueindex SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 2147483647
powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1
powercfg /setdcvalueindex SCHEME_CURRENT SUB_VIDEO VIDEOIDLE 10800
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
echo Original power settings restored.
pause
