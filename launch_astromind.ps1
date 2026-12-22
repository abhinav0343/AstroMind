Set-Location "c:\Users\Abhinav Kumar\OneDrive\Desktop\AstroMind"
$envDir = "C:\Users\Abhinav Kumar\.conda\envs\astromind"
$env:PATH = "$envDir;$envDir\Scripts;$envDir\Library\bin;$env:PATH"
Start-Process "http://localhost:8501"
& "$envDir\python.exe" -m streamlit run "src\app\streamlit_app.py" --server.port 8501 --server.headless true
