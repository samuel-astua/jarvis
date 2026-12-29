"""A temporary Postgres server for the tests. Set JARVIS_TEST_POSTGRES to use another one."""

import os
import shutil
import subprocess
from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import psycopg
import pytest
from psycopg.sql import SQL, Identifier


def _programs() -> Path | None:
    """Find the folder with the Postgres programs. On Linux it is often not in the PATH."""
    if found := shutil.which("initdb"):
        return Path(found).parent
    folders = [*Path("/usr/lib/postgresql").glob("*/bin"), *Path("/usr").glob("pgsql-*/bin")]
    return next((folder for folder in sorted(folders) if (folder / "initdb").exists()), None)


@pytest.fixture(scope="session")
def postgres_server() -> Generator[str]:
    if other := os.environ.get("JARVIS_TEST_POSTGRES"):
        yield other  # For example a container: "host=127.0.0.1 port=5433 user=postgres password=x"
        return
    programs = _programs()
    if programs is None:
        pytest.skip("Postgres is not installed")
    # The path must be short, because it also holds the socket. No network port is opened.
    with TemporaryDirectory(prefix="pg") as folder:
        environment = os.environ | {"LC_ALL": "C"}

        def run(program: str, *arguments: str) -> None:
            command = [str(programs / program), "-D", f"{folder}/data", *arguments]
            subprocess.run(command, check=True, capture_output=True, env=environment)  # noqa: S603

        run("initdb", "-U", "test", "-A", "trust", "-E", "UTF8", "--no-sync")
        options = f"-k {folder} -c listen_addresses='' -c fsync=off"
        run("pg_ctl", "-w", "-l", f"{folder}/log", "-o", options, "start")
        try:
            yield f"host={folder} user=test"
        finally:
            run("pg_ctl", "-w", "-m", "immediate", "stop")


@pytest.fixture
def postgres_url(postgres_server: str) -> str:
    """Return the address of a new, empty database."""
    name = f"test_{uuid4().hex}"
    with psycopg.connect(f"{postgres_server} dbname=postgres", autocommit=True) as connection:
        connection.execute(SQL("CREATE DATABASE {}").format(Identifier(name)))
    return f"{postgres_server} dbname={name}"
