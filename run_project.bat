@echo off
echo Starting FinSense AI...

:: Start Backend
start "FinSense Backend" cmd /k "call start_backend.bat"

:: Start Frontend
start "FinSense Frontend" cmd /k "call start_frontend.bat"

echo.
echo ===================================================
echo FinSense AI is running!
echo.
echo Backend API: http://localhost:8000/docs
echo Frontend UI: http://localhost:3000
echo.
echo Keep these windows open. Close them to stop the app.
echo ===================================================
pause
