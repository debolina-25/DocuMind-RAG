
from pathlib import Path
from uuid import UUID

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 900
    chunk_overlap: int = 150
    default_top_k: int = 8

    data_dir: Path = Path("data")
    max_upload_mb: int = 25

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()


SESSIONS_DIR = settings.data_dir / "sessions"


def get_workspace_dirs(workspace_id: str) -> tuple[Path, Path]:
    """Return isolated upload and index directories for one session."""

    try:
        safe_id = str(UUID(workspace_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid workspace ID.") from exc

    workspace_dir = SESSIONS_DIR / safe_id

    upload_dir = workspace_dir / "uploads"
    index_dir = workspace_dir / "index"

    upload_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    return upload_dir, index_dir
