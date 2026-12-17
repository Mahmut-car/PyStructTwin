from pathlib import Path
import py_compile


def test_dashboard_app_compiles_cleanly():
    app_path = Path("dashboard/app.py")
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)
