from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    scout_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    executor_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    scout_dim: int = 896
    executor_dim: int = 1536
    bottleneck_dim: int = 256
    num_latent_tokens: int = 8
    num_task_classes: int = 4
    num_private_classes: int = 2
    lambda_max: float = 1.0


settings = Settings()
