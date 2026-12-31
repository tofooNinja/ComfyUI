import asyncio
import hashlib
import os

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import folder_paths
from app import model_download
from app.model_download import ModelDownloadError, validate_download_request

HF_URL = "https://huggingface.co/org/repo/resolve/main/model.safetensors"
WEIGHTS_SHA = hashlib.sha256(b"weights").hexdigest()


def test_valid_request_resolves_into_folder():
    dest = validate_download_request(HF_URL, "vae", "model.safetensors")
    assert os.path.dirname(dest) == os.path.abspath(folder_paths.get_folder_paths("vae")[0])
    assert os.path.basename(dest) == "model.safetensors"


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/org/repo/resolve/main/model.safetensors",
        "https://example.com/model.safetensors",
        "https://huggingface.co.evil.com/model.safetensors",
        "ftp://huggingface.co/model.safetensors",
        "not a url",
    ],
)
def test_rejects_untrusted_urls(url):
    with pytest.raises(ModelDownloadError):
        validate_download_request(url, "vae", "model.safetensors")


@pytest.mark.parametrize("folder", ["custom_nodes", "configs", "diffusers", "does_not_exist", "../vae"])
def test_rejects_bad_folders(folder):
    with pytest.raises(ModelDownloadError):
        validate_download_request(HF_URL, folder, "model.safetensors")


@pytest.mark.parametrize(
    "filename",
    ["../model.safetensors", "sub/model.safetensors", "..", ".hidden.safetensors", "", "model.py", "a\\b.safetensors"],
)
def test_rejects_bad_filenames(filename):
    with pytest.raises(ModelDownloadError):
        validate_download_request(HF_URL, "vae", filename)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A model host that redirects to another origin, and the headers both have seen."""
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(tmp_path)], {".safetensors"}))
    monkeypatch.setitem(model_download.TOKEN_ENV, "127.0.0.1", "CIVITAI_TOKEN")
    monkeypatch.setenv("CIVITAI_TOKEN", "tok")
    seen = {}

    async def run(scenario):
        async def host(request):
            seen["host"] = request.headers.get("Authorization")
            raise web.HTTPFound(str(storage.make_url("/file")))

        async def file(request):
            seen["storage"] = request.headers.get("Authorization")
            return web.Response(body=b"weights")

        a, b, c = web.Application(), web.Application(), web.Application()
        a.router.add_get("/model", host)
        b.router.add_get("/file", file)
        manager, routes = model_download.ModelDownloadManager(), web.RouteTableDef()
        manager.add_routes(routes)
        c.add_routes(routes)
        async with TestServer(a) as origin, TestServer(b) as storage, TestClient(TestServer(c)) as client:
            await scenario(manager, str(origin.make_url("/model")), client)

    return tmp_path, seen, lambda scenario: asyncio.run(run(scenario))


def _task(url, expected=None):
    return {"url": url, "downloaded": 0, "total": None, "progress": 0.0, "error": None, "status": "created",
            "expected_sha256": expected, "sha256": None}


def test_token_goes_to_the_model_host_only(served):
    path, seen, run = served

    async def scenario(manager, url, client):
        task = _task(url, WEIGHTS_SHA)
        await manager._download(task, str(path / "a.safetensors"))
        assert (task["status"], task["sha256"]) == ("completed", WEIGHTS_SHA)
        r = await client.get("/models/sha256?folder=vae&filename=a.safetensors")
        assert (await r.json())["sha256"] == WEIGHTS_SHA
        assert (await client.get("/models/sha256?folder=vae&filename=../b.safetensors")).status == 404
        assert (await client.get("/models/sha256?folder=custom_nodes&filename=x")).status == 400

    run(scenario)
    assert seen == {"host": "Bearer tok", "storage": None}


def test_wrong_checksum_is_not_installed(served):
    path, _, run = served

    async def scenario(manager, url, client):
        task = _task(url, "0" * 64)
        await manager._download(task, str(path / "a.safetensors"))
        assert task["status"] == "failed" and "checksum" in task["error"]

    run(scenario)
    assert list(path.iterdir()) == []
