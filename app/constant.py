from pathlib import Path

BASE_DIR = Path(__file__).parent.parent.resolve()


CONFIG_ROOT = 'config'
DEFAULT_ENV_VARS_PATH = BASE_DIR / "config.env"
PDF_PATH = BASE_DIR / "data" / "resume.pdf"