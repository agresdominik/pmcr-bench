"""pmcr command-line interface."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.table import Table

from . import export as export_mod
from . import pipeline as pl
from .config import ALL_TASKS, Config, load_config
from .db import DB
from .http import make_client
from .llm import LLM, LLMError

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = pl.console


class State:
    cfg: Config
    db: DB


state = State()

TasksOpt = Annotated[Optional[str], typer.Option(help=f"Comma list of tasks: {','.join(ALL_TASKS)}")]
LimitOpt = Annotated[Optional[int], typer.Option(help="Process at most N rows in this stage")]


def _tasks(value: str | None) -> list[str]:
    if not value:
        return list(state.cfg.tasks)
    names = [t.strip() for t in value.split(",") if t.strip()]
    bad = [t for t in names if t not in ALL_TASKS]
    if bad:
        raise typer.BadParameter(f"unknown task(s): {bad}; choose from {ALL_TASKS}")
    return names


def _llm() -> LLM:
    try:
        return LLM(state.cfg.llm)
    except LLMError as e:
        console.print(f"[red]{e}")
        raise typer.Exit(1) from e


def _runtime_provenance() -> dict:
    key = "mistral_api" if state.cfg.llm.provider == "mistral" else "llama_server"
    return {key: state.db.get_meta("llm_props", {})}


def _show(name: str, counts: dict) -> None:
    console.print(f"[green]{name}[/green]: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


@app.callback()
def main(
    config: Annotated[Path, typer.Option(help="Pipeline config")] = Path("config/pipeline.yml"),
    work: Annotated[Optional[Path], typer.Option(help="Override work_dir")] = None,
    cutoff: Annotated[Optional[str], typer.Option(help="Override cutoff (YYYY-MM-DD)")] = None,
) -> None:
    """Build a post-cutoff radiology image dataset from PubMed Central case reports."""
    cfg = load_config(config)
    if work:
        cfg.work_dir = work
    if cutoff:
        cfg.cutoff = dt.date.fromisoformat(cutoff)
    state.cfg = cfg
    state.db = DB(cfg.work_dir / "state.db")


@app.command()
def search(limit: LimitOpt = None) -> None:
    """Find candidate articles on Europe PMC."""
    with make_client() as client:
        _show("search", pl.stage_search(state.cfg, state.db, client, limit))


@app.command()
def fetch(limit: LimitOpt = None) -> None:
    """Download PMC metadata + JATS XML (license / retraction / preprint checks)."""
    with make_client() as client:
        _show("fetch", pl.stage_fetch(state.cfg, state.db, client, limit))


@app.command()
def parse(limit: LimitOpt = None) -> None:
    """Parse XML: dates (cutoff check) and figures."""
    _show("parse", pl.stage_parse(state.cfg, state.db, limit))


@app.command()
def prefilter(
    recheck: Annotated[bool, typer.Option(help="Re-apply current rules to already filtered/downloaded figures")] = False,
) -> None:
    """Rule-based caption filter (CT/MRI/X-ray only, no reused or non-radiology figures)."""
    _show("prefilter", pl.stage_prefilter(state.cfg, state.db, recheck))


@app.command()
def download() -> None:
    """Download candidate images, convert to PNG, dedupe."""
    with make_client() as client:
        _show("download", pl.stage_download(state.cfg, state.db, client))


SkipVisionOpt = Annotated[bool, typer.Option("--skip-vision", help="No LLM image check; caption rules decide")]


@app.command()
def vision(limit: LimitOpt = None, skip_vision: SkipVisionOpt = False) -> None:
    """LLM image filter (keeps only CT/MRI/X-ray images; output is metadata only)."""
    if skip_vision:
        state.cfg.llm.vision.enabled = False
    _show("vision", pl.stage_vision(state.cfg, state.db, _llm() if state.cfg.llm.vision.enabled else None, limit))


@app.command()
def link(limit: LimitOpt = None) -> None:
    """LLM links figures to sentences and picks verbatim diagnosis/history spans."""
    _show("link", pl.stage_link(state.cfg, state.db, _llm(), limit))


@app.command()
def generate(limit: LimitOpt = None) -> None:
    """LLM writes MCQ distractor candidates (validated, tagged source=llm)."""
    _show("distractors", pl.stage_distractors(state.cfg, state.db, _llm(), limit))


@app.command("export")
def export_cmd(
    out: Annotated[Optional[Path], typer.Option(help="Output folder")] = None,
    tasks: TasksOpt = None,
    limit: Annotated[Optional[int], typer.Option(help="Keep a seeded random subset of N items")] = None,
    seed: Annotated[Optional[int], typer.Option()] = None,
    distractors: Annotated[Optional[str], typer.Option(help="llm | papers | mixed")] = None,
    status: Annotated[str, typer.Option(help="Review statuses to include")] = "auto,accepted",
) -> None:
    """Write the dataset folder (items.jsonl, tasks/*.jsonl, images/, manifest.csv, datacard.md)."""
    if distractors and distractors not in ("llm", "papers", "mixed"):
        raise typer.BadParameter("--distractors must be llm, papers or mixed")
    out = out or state.cfg.out_dir or state.cfg.default_out_dir()
    res = export_mod.export(state.cfg, state.db, out, _tasks(tasks), limit, seed, distractors,
                            [s.strip() for s in status.split(",")], provenance=_runtime_provenance())
    _show("export", {"items": res["items"], "articles": res["articles"], **res["tasks"]})
    console.print(f"Dataset written to [bold]{res['out']}[/bold]")


@app.command("verify")
def verify_cmd(dataset: Path) -> None:
    """Check an exported dataset: verbatim text, LLM-output placement, cutoff, images."""
    from .verify import verify

    stats, problems = verify(dataset, state.cfg.work_dir)
    _show("verify", dict(sorted(stats.items())))
    for p in problems[:50]:
        console.print(f"[red]✗[/red] {p}")
    if problems:
        console.print(f"[red]{len(problems)} problem(s)[/red]")
        raise typer.Exit(1)
    console.print("[green]✓ all checks passed[/green]")


@app.command()
def review(
    dataset: Path,
    sample: Annotated[int, typer.Option(help="Stratified random sample size")] = 100,
    seed: Annotated[int, typer.Option()] = 42,
    port: Annotated[int, typer.Option()] = 7860,
) -> None:
    """Open the spot-check review UI (needs: uv sync --group review)."""
    from .review_app import launch

    launch(dataset, state.cfg.work_dir / "reviews.jsonl", sample, seed, port)


@app.command()
def stats() -> None:
    """Show the pipeline funnel."""
    f = export_mod.funnel(state.db)
    for name in ("articles", "figures"):
        table = Table(title=name)
        for col in ("status", "reason", "n"):
            table.add_column(col)
        for (s, r), n in sorted(f[name].items(), key=lambda kv: -kv[1]):
            table.add_row(s, r or "-", str(n))
        console.print(table)


@app.command()
def retry() -> None:
    """Reset rows in status 'error' so their stage runs again."""
    back = {"fetch": "found", "parse": "fetched", "link": "parsed"}
    fig_back = {"download": "candidate", "vision": "downloaded"}
    n = 0
    for row in state.db.articles("error"):
        stage = (row["reason"] or "").split(":")[0]
        if stage in back:
            state.db.update_article(row["pmcid"], status=back[stage], reason=None)
            n += 1
    for fig in state.db.figures("error"):
        stage = (fig["reason"] or "").split(":")[0]
        if stage in fig_back:
            state.db.update_figure(fig["key"], status=fig_back[stage], reason=None)
            n += 1
    state.db.commit()
    console.print(f"reset {n} row(s)")


@app.command()
def run(
    limit: Annotated[Optional[int], typer.Option(help="Search at most N new articles (pilot)")] = None,
    tasks: TasksOpt = None,
    out: Annotated[Optional[Path], typer.Option()] = None,
    skip_search: Annotated[bool, typer.Option(help="Continue with already found articles")] = False,
    skip_vision: SkipVisionOpt = False,
) -> None:
    """Run every stage needed for the selected tasks, then export."""
    cfg, db = state.cfg, state.db
    if skip_vision:
        cfg.llm.vision.enabled = False
    chosen = _tasks(tasks)
    needs_link = bool({"mcq_diagnosis", "vignette", "open_findings"} & set(chosen))
    needs_distractors = bool({"mcq_diagnosis", "vignette"} & set(chosen)) and cfg.distractors in ("llm", "mixed")
    llm = _llm() if (cfg.llm.vision.enabled or needs_link or needs_distractors) else None
    if llm:
        db.set_meta("llm_props", llm.props())
    with make_client() as client:
        if not skip_search:
            _show("search", pl.stage_search(cfg, db, client, limit))
        _show("fetch", pl.stage_fetch(cfg, db, client))
        _show("parse", pl.stage_parse(cfg, db))
        _show("prefilter", pl.stage_prefilter(cfg, db))
        _show("download", pl.stage_download(cfg, db, client))
    _show("vision", pl.stage_vision(cfg, db, llm))
    if needs_link:
        _show("link", pl.stage_link(cfg, db, llm))
    if needs_distractors:
        _show("distractors", pl.stage_distractors(cfg, db, llm))
    out = out or cfg.out_dir or cfg.default_out_dir()
    res = export_mod.export(cfg, db, out, chosen, provenance=_runtime_provenance())
    _show("export", {"items": res["items"], "articles": res["articles"], **res["tasks"]})
    console.print(f"Dataset written to [bold]{res['out']}[/bold]")


if __name__ == "__main__":
    app()
