from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    year: int
    fill_year: int  # 0 = off
    from_day: str  # MM-DD
    to_day: str
    max_cloud: float = 80.0
    workers: int = 4
    balance_passes: int = 8

    def window(self, year: int) -> tuple[str, str]:
        start_year = (
            year - 1 if self.from_day > self.to_day else year
        )  # crosses New Year
        return f"{start_year}-{self.from_day}", f"{year}-{self.to_day}"
