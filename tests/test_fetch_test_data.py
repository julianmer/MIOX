####################################################################################################
#                                     test_fetch_test_data.py                                      #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: scripts/fetch_test_data.py against local sources (git repositories, file:// URLs, a     #
#          local HTTP server), no network: a source counts as fetched only once its marker is      #
#          written, a cut download leaves nothing under the target name, a changed pin fetches     #
#          again, a folder from before markers is marked without a download, one failing source    #
#          leaves the others running and the exit status non-zero, and a source cut mid-way is set #
#          aside whole and resumed by the next run.                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "fetch_test_data.py"
_spec = importlib.util.spec_from_file_location("fetch_test_data", SCRIPT)
fetch_test_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_test_data)


@pytest.fixture
def fetcher(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_test_data.time, "sleep", lambda seconds: None)
    return fetch_test_data.DataFetcher(tmp_path / "data", everything=False, retries=1)


def upstream(root: Path, contents: list[str]) -> tuple[str, list[str]]:
    """A local repository with one commit per entry of ``contents`` (data.txt), its file:// URL
    and the commits."""
    repo = root / "upstream"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(git + ["init", "--quiet"], cwd=repo, check=True)
    for key in ("uploadpack.allowAnySHA1InWant", "uploadpack.allowFilter"):
        subprocess.run(git + ["config", key, "true"], cwd=repo, check=True)
    commits = []
    for content in contents:
        (repo / "data.txt").write_text(content)
        subprocess.run(git + ["add", "data.txt"], cwd=repo, check=True)
        subprocess.run(git + ["commit", "--quiet", "-m", content], cwd=repo, check=True)
        commits.append(subprocess.run(git + ["rev-parse", "HEAD"], cwd=repo, check=True,
                                      capture_output=True, text=True).stdout.strip())
    return repo.as_uri(), commits


def make_zip(path: Path, members: dict[str, str]) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return path.as_uri()


@pytest.fixture
def cut_server():
    """An HTTP server that announces 1000 bytes and sends 10."""
    class Cut(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 10)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_failed_clone_is_not_present_next_run(fetcher, tmp_path):
    url, (commit,) = upstream(tmp_path, ["one"])
    dest = fetcher.dest / "repo"
    fetcher.COMMITS = {"repo": commit}
    with pytest.raises(subprocess.CalledProcessError):
        fetcher.repository(dest, url + "-missing", None)
    assert (dest / ".git").is_dir()
    assert fetcher.repository_status(dest, url, None)[0]
    fetcher.repository(dest, url, None)
    assert (dest / "data.txt").read_text() == "one"
    assert fetcher.repository_status(dest, url, None) == (False, fetcher.COMPLETE)


def test_changed_pin_fetches_again(fetcher, tmp_path):
    url, (first, second) = upstream(tmp_path, ["one", "two"])
    dest = fetcher.dest / "repo"
    fetcher.COMMITS = {"repo": first}
    fetcher.repository(dest, url, None)
    assert (dest / "data.txt").read_text() == "one"
    fetcher.COMMITS = {"repo": second}
    fetch, state = fetcher.repository_status(dest, url, None)
    assert fetch and state.startswith("stale pin")
    fetcher.repository(dest, url, None)
    assert (dest / "data.txt").read_text() == "two"
    assert fetcher.marker(dest)["commit"] == second


def test_changed_url_fetches_a_file_again(fetcher, tmp_path):
    one, two = tmp_path / "one.txt", tmp_path / "two.txt"
    one.write_text("one")
    two.write_text("two")
    dest = fetcher.dest / "files"
    fetcher.files(dest, {"data.txt": one.as_uri()})
    fetcher.files(dest, {"data.txt": two.as_uri()})
    assert (dest / "data.txt").read_text() == "two"
    assert fetcher.marker(dest) == {"files": {"data.txt": two.as_uri()}}


def test_second_archive_failing_leaves_the_source_unmarked(fetcher, tmp_path):
    first = make_zip(tmp_path / "a.zip", {"a.txt": "a"})
    second = (tmp_path / "b.zip").as_uri()  # not there yet
    dest = fetcher.dest / "archives"
    with pytest.raises(OSError):
        fetcher.archive(dest, (first, second))
    assert (dest / "a.txt").is_file()
    assert not (dest / fetcher.MARKER).exists()
    assert fetcher.archive_status(dest, (first, second)) == (True, "1 of 2 archives to fetch")
    make_zip(tmp_path / "b.zip", {"b.txt": "b"})
    (tmp_path / "a.zip").unlink()  # the first archive is not fetched again
    fetcher.archive(dest, (first, second))
    assert (dest / "b.txt").is_file()
    assert fetcher.marker(dest) == {"urls": [first, second]}


def test_cut_download_leaves_no_file_under_the_target_name(fetcher, cut_server):
    dest = fetcher.dest / "files"
    with pytest.raises(OSError):
        fetcher.files(dest, {"data.bin": f"{cut_server}/data.bin"})
    assert not (dest / "data.bin").exists()
    assert not (dest / fetcher.MARKER).exists()
    assert fetcher.files_status(dest, {"data.bin": f"{cut_server}/data.bin"})[0]


def test_zenodo_file_of_another_checksum_is_not_kept(fetcher, tmp_path, monkeypatch):
    source = tmp_path / "scan.dat"
    source.write_bytes(b"data")
    entry = {"key": "scan.dat", "size": 4, "checksum": "md5:0", "links": {"self": source.as_uri()}}
    urlopen = fetch_test_data.urllib.request.urlopen

    def records(url, *args, **kwargs):
        if str(url).startswith("https://zenodo.org/api/records/"):
            return io.BytesIO(json.dumps({"files": [entry]}).encode())
        return urlopen(url, *args, **kwargs)

    monkeypatch.setattr(fetch_test_data.urllib.request, "urlopen", records)
    dest = fetcher.dest / "zenodo"
    with pytest.raises(OSError, match="checksum"):
        fetcher.zenodo(dest, "1", ("scan.dat",))
    assert not (dest / "scan.dat").exists()
    entry["checksum"] = "md5:8d777f385d3dfec8815d20f7496026dc"  # md5 of b"data"
    fetcher.zenodo(dest, "1", ("scan.dat",))
    assert (dest / "scan.dat").read_bytes() == b"data"
    assert fetcher.zenodo_status(dest, "1", ("scan.dat",)) == (False, fetcher.COMPLETE)


def test_dataverse_takes_the_wanted_folders_and_checks_their_checksums(fetcher, tmp_path,
                                                                      monkeypatch):
    server = tmp_path / "server"
    for number in (1, 2):
        (server / "api/access/datafile").mkdir(parents=True, exist_ok=True)
        (server / f"api/access/datafile/{number}").write_bytes(b"data")
    entries = [  # the dataset listing: one file in a wanted folder, one outside
        {"directoryLabel": "Egg/1", "dataFile": {"id": 1, "filename": "fid", "filesize": 4,
                                                 "md5": "0"}},
        {"dataFile": {"id": 2, "filename": "Chip.zip", "filesize": 4, "md5": "0"}},
    ]
    urlopen = fetch_test_data.urllib.request.urlopen

    def listing(url, *args, **kwargs):
        if str(url).startswith(server.as_uri() + "/api/datasets/"):
            return io.BytesIO(json.dumps({"data": {"latestVersion": {"files": entries}}}).encode())
        return urlopen(url, *args, **kwargs)

    monkeypatch.setattr(fetch_test_data.urllib.request, "urlopen", listing)
    dest, args = fetcher.dest / "dataverse", (server.as_uri(), "doi:1", ("Egg/",))
    with pytest.raises(OSError, match="checksum"):
        fetcher.dataverse(dest, *args)
    assert not (dest / "Egg/1/fid").exists()
    entries[0]["dataFile"]["md5"] = "8d777f385d3dfec8815d20f7496026dc"  # md5 of b"data"
    fetcher.dataverse(dest, *args)
    assert (dest / "Egg/1/fid").read_bytes() == b"data" and not (dest / "Chip.zip").exists()
    assert fetcher.dataverse_status(dest, *args) == (False, fetcher.COMPLETE)


def test_container_member_of_another_crc_is_not_kept(fetcher, tmp_path, monkeypatch):
    member = tmp_path / "member"
    member.write_bytes(b"data")
    entry = {"key": "data/scan.mat", "size": 4, "crc": 0, "links": {"content": member.as_uri()}}
    url = "https://repository.example/api/records/1/files/data.zip/container"
    urlopen = fetch_test_data.urllib.request.urlopen

    def listing(address, *args, **kwargs):
        if address == url:
            return io.BytesIO(json.dumps({"entries": [entry]}).encode())
        return urlopen(address, *args, **kwargs)

    monkeypatch.setattr(fetch_test_data.urllib.request, "urlopen", listing)
    dest, members = fetcher.dest / "container", {"scan.mat": "data/scan.mat"}
    with pytest.raises(OSError, match="CRC-32"):
        fetcher.container(dest, url, members)
    assert not (dest / "scan.mat").exists()
    entry["crc"] = 0xADF3F363  # CRC-32 of b"data"
    (dest / "scan.mat").write_bytes(b"dat")  # cut short by an earlier fetch: fetched again
    fetcher.container(dest, url, members)
    assert (dest / "scan.mat").read_bytes() == b"data"
    assert fetcher.container_status(dest, url, members) == (False, fetcher.COMPLETE)


def test_folders_from_before_markers_are_marked_without_a_download(fetcher, tmp_path):
    files = fetcher.dest / "files"
    files.mkdir(parents=True)
    (files / "data.txt").write_text("data")
    missing = (tmp_path / "missing.txt").as_uri()  # a download would fail
    assert fetcher.files_status(files, {"data.txt": missing}) == (False, fetcher.VERIFIED)
    fetcher.files(files, {"data.txt": missing})
    assert fetcher.marker(files) == {"files": {"data.txt": missing}}

    url, (commit,) = upstream(tmp_path, ["one"])
    repo = fetcher.dest / "repo"
    fetcher.COMMITS = {"repo": commit}
    fetcher.repository(repo, url, None)
    (repo / fetcher.MARKER).unlink()
    assert fetcher.repository_status(repo, url, None) == (False, fetcher.VERIFIED)
    fetcher.repository(repo, url + "-missing", None)  # a fetch would fail
    assert fetcher.marker(repo)["commit"] == commit


def test_failing_source_leaves_the_others_running_and_the_exit_status_non_zero(
        fetcher, tmp_path, monkeypatch):
    good = tmp_path / "good.txt"
    good.write_text("good")
    sources = [
        ("broken", fetcher.files, fetcher.files_status,
         (fetcher.dest / "broken", {"x.txt": (tmp_path / "missing.txt").as_uri()})),
        ("fine", fetcher.files, fetcher.files_status,
         (fetcher.dest / "fine", {"good.txt": good.as_uri()})),
    ]
    monkeypatch.setattr(fetcher, "sources", lambda: iter(sources))
    with pytest.raises(SystemExit) as exit_info:
        fetcher.run()
    assert exit_info.value.code and "broken" in exit_info.value.code
    assert fetcher.failed == ["broken"]
    assert (fetcher.dest / "fine" / "good.txt").read_text() == "good"
    assert (fetcher.dest / "fine" / fetcher.MARKER).is_file()
    assert fetcher.check() == 1


def test_source_cut_mid_way_is_set_aside_whole_and_resumed(fetcher, tmp_path, monkeypatch):
    image, sidecar = tmp_path / "image.nii", tmp_path / "image.json"
    image.write_text("image")
    dest = fetcher.dest / "halves"
    urls = {"image.nii": image.as_uri(), "image.json": sidecar.as_uri()}
    sources = [("halves", fetcher.files, fetcher.files_status, (dest, urls))]
    monkeypatch.setattr(fetcher, "sources", lambda: iter(sources))
    with pytest.raises(SystemExit):
        fetcher.run()  # the image arrives, its sidecar does not
    assert not dest.exists()
    assert (fetcher.dest / "halves.part" / "image.nii").read_text() == "image"

    image.unlink()  # fetched again it would fail: the next run resumes instead
    sidecar.write_text("sidecar")
    fetcher.run()
    assert not (fetcher.dest / "halves.part").exists()
    assert (dest / "image.nii").read_text() == "image"
    assert (dest / "image.json").read_text() == "sidecar"
    assert (dest / fetcher.MARKER).is_file()
