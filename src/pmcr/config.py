"""Pipeline configuration: config/pipeline.yml plus .env overrides."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

TaskName = Literal["modality_region", "mcq_diagnosis", "vignette", "open_findings"]
ALL_TASKS: tuple[TaskName, ...] = ("modality_region", "mcq_diagnosis", "vignette", "open_findings")
DistractorMode = Literal["llm", "papers", "mixed"]


class SearchCfg(BaseModel):
    pub_types: list[str] = ["Case Reports"]
    text_terms: list[str] = []
    mesh_terms: list[str] = []
    journals: list[str] = []
    extra_query: str | None = None
    page_size: int = 1000
    preprint_check: bool = True


class ExcludeCfg(BaseModel):
    journal_patterns: list[str] = ["veterin", r"\banimal", "primatolog", r"\bzoo(?:s|log\w*)?\b", "wildlife"]
    # Narrow on purpose: "cat scratch disease", "dog bite", "calf pain" or a "canine tooth" are human cases.
    title_patterns: list[str] = [
        r"\b(?:feline|equine|bovine|ovine|caprine|porcine|murine)\b",
        # up to two words between ("in a 7-year-old Labrador dog") but not "in a child with cat-scratch ..."
        r"\bin\s+(?:a|an|two|three|four|\d+)\s+(?:(?!(?:with|and|or|of|after|from|for|by|due|to|presenting)\b)"
        r"[\w\-\u2010\u2011]+\s+){0,2}(?:dogs?|cats?|horses?|mares?|cows?|calves|sheep|goats?|pigs?|rabbits?|ferrets?|parrots?|"
        r"birds?|rats?|mice|monkeys?|macaques?|primates?)\b(?![- ]scratch)",
    ]


class StageLLM(BaseModel):
    max_tokens: int = 1000
    temperature: float = 0.0
    thinking: bool = False
    enabled: bool = True


class LLMCfg(BaseModel):
    provider: Literal["llama", "mistral"] = "llama"
    base_url: str = "http://localhost:8080/v1"
    model: str = "qwen3.6-35b-a3b"
    api_key: str | None = None
    timeout_s: float = 900
    image_max_side: int = 512
    seed: int = 42
    vision: StageLLM = StageLLM(max_tokens=300)
    link: StageLLM = StageLLM(max_tokens=4000)
    distractors: StageLLM = StageLLM(max_tokens=400)


class Config(BaseModel):
    cutoff: dt.date
    window_start: dt.date | None = None
    window_end: dt.date | None = None
    search: SearchCfg = SearchCfg()
    licenses: list[str] = []
    exclude: ExcludeCfg = ExcludeCfg()
    min_image_side: int = 256
    phash_max_distance: int = 0
    http_concurrency: int = 6
    llm: LLMCfg = LLMCfg()
    tasks: list[TaskName] = list(ALL_TASKS)
    distractors: DistractorMode = "mixed"
    seed: int = 42
    work_dir: Path = Path("work")
    out_dir: Path | None = None
    contact_email: str | None = Field(default=None, description="only sent to NCBI if configured")
    ncbi_api_key: str | None = None

    @property
    def start(self) -> dt.date:
        return self.window_start or self.cutoff

    @property
    def end(self) -> dt.date:
        return self.window_end or dt.date.today()

    def license_ok(self, code: str | None) -> bool:
        allowed = {lic.strip().upper() for lic in self.licenses}
        return bool(code) and code.strip().upper() in allowed

    def default_out_dir(self) -> Path:
        return Path("datasets") / f"pmcr-{self.cutoff.isoformat()}-{dt.date.today().isoformat()}"


def load_config(path: Path | str = "config/pipeline.yml", env_file: Path | str | None = ".env") -> Config:
    if env_file and Path(env_file).exists():
        load_dotenv(env_file, override=False)
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cfg = Config.model_validate(raw)
    env = os.environ
    if env.get("LLM_PROVIDER"):
        provider = env["LLM_PROVIDER"].lower()
        if provider not in ("llama", "mistral"):
            raise ValueError("LLM_PROVIDER must be 'llama' or 'mistral'")
        cfg.llm.provider = provider
    if env.get("LLM_BASE_URL"):
        cfg.llm.base_url = env["LLM_BASE_URL"]
    if env.get("LLM_MODEL"):
        cfg.llm.model = env["LLM_MODEL"]
    if cfg.llm.provider == "mistral":
        cfg.llm.api_key = env.get("MISTRAL_API_KEY") or env.get("LLM_API_KEY") or cfg.llm.api_key
    else:
        cfg.llm.api_key = env.get("LLM_API_KEY") or env.get("LLAMA_API_KEY") or cfg.llm.api_key
    cfg.contact_email = env.get("CONTACT_EMAIL") or cfg.contact_email
    cfg.ncbi_api_key = env.get("NCBI_API_KEY") or cfg.ncbi_api_key
    return cfg
