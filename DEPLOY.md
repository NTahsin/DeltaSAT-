# Hosting DeltaSAT as a public website

DeltaSAT is a FastAPI backend (`demo/app.py`) that also serves the WebGIS
pages, so one server is the whole website: the home page is `/` and the
toolkit is `/toolkit.html`. GitHub Pages alone cannot run it, because every
analysis runs in Python on the server.

Locally nothing changes: `cd demo && python run.py`.

## What the server version adds

| Change | File | Why |
|---|---|---|
| Job queue: at most `MAX_CONCURRENT_JOBS` run at once, at most `MAX_QUEUED_JOBS` wait; more get "server busy" (HTTP 429) | `demo/app.py` | A few visitors pressing *Run all analyses* at once can't exhaust the server's memory |
| Input checks: known analyses only, valid years, a valid polygon of ≤ 500 points, optional area and year-span limits | `demo/app.py` | Malformed or oversized jobs are refused before they run |
| Cleanup: finished jobs and their files are deleted after `JOB_TTL_HOURS`; the data cache is never touched | `demo/app.py` | Results no longer fill the disk |
| `DATA_OFFLINE=1`: use only the cached database, never call the GitHub API | `demo/geodata.py` | Shared server addresses hit GitHub's API rate limit |
| `prefetch_data.py`: downloads the whole database into the cache once | `demo/prefetch_data.py` | Used when the image is built |
| `HOST` setting; no browser is opened on a server; one worker | `demo/run.py` | A server must listen on `0.0.0.0` |
| The page shows the server's reason when a job is refused, the queue position while waiting, and a clear message if the server restarted | `demo/toolkit.html` | Visitors know what happened |
| `Dockerfile`, `.dockerignore` | root | One image that runs anywhere |
| `render.yaml` | root | Render setup: Standard plan, persistent disk, settings |
| `deploy/oracle-setup.sh` | `deploy/` | One-command install on an Ubuntu server (Oracle Cloud) |
| `huggingface/README.md` | `huggingface/` | The Space's README with the settings Hugging Face needs |
| `.gitignore` | root | Keeps the multi-GB `_jobs/` cache out of git |

## Database size

| Folder | Files | Size |
|---|---|---|
| `geotiffs/01_Fused index` | 150 | ≈ 3.2 GB |
| `geotiffs/00_MNDWI` | 151 | ≈ 2.5 GB |
| `meghna estuary` (gauges) | 11 | ≈ 0.13 GB |

By default both index folders are baked into the image (≈ 5.7 GB). To halve
that, change the Dockerfile line to `ARG PREFETCH_KINDS="fused"`. The
*MNDWI only* option then reports that no scenes are cached; remove it from
the menu in `toolkit.html`, or keep it with `DATA_OFFLINE=0`, so MNDWI scenes
are downloaded when first used.

## Option A — Hugging Face Space

Docker Spaces need a Hugging Face PRO subscription; check their current
pricing. The included *CPU basic* hardware (2 vCPU, 16 GB RAM) is enough for
the example job below. A Space sleeps after a period without visitors and
wakes on the next visit; jobs and results are lost when it sleeps or
restarts.

1. On huggingface.co: **New Space** → SDK **Docker** → **Blank** → hardware
   **CPU basic**, licence **apache-2.0**, visibility **Public**.
2. In the Space's **Settings → Variables and secrets**, add a secret
   `GITHUB_TOKEN` (a GitHub fine-grained token with read-only access to
   public repositories) so the database download is not rate-limited.
3. Upload with the Hugging Face command-line tool (it handles the PDF and
   other binary files, which a plain `git push` to a Space may refuse):

   ```bash
   pip install -U huggingface_hub
   hf auth login
   hf upload <user>/<space> huggingface/README.md README.md --repo-type space
   hf upload <user>/<space> . . --repo-type space \
       --exclude ".git/*" --exclude "*_jobs/*" --exclude "*.venv/*" \
       --exclude "*__pycache__*" --exclude "huggingface/*" --exclude "README.md"
   ```

   `huggingface/README.md` becomes the Space's README (it carries the
   settings block Hugging Face needs); the GitHub README stays unchanged.
4. The build downloads the database (≈ 5.7 GB), so it takes a while. Follow
   it under **Logs**.
5. Open `https://<user>-<space>.hf.space/toolkit.html`. Link that address
   from the GitHub README and the user manual.

To update the Space later, run the second `hf upload` command again.

## Option B — any server with Docker (VPS, university server)

```bash
git clone https://github.com/NTahsin/DeltaSAT-.git && cd DeltaSAT-
docker build -t deltasat .
docker run -d --name deltasat --restart unless-stopped -p 7860:7860 deltasat
```

For HTTPS on your own domain, put a reverse proxy in front, for example
Caddy: `caddy reverse-proxy --from deltasat.example.org --to localhost:7860`.

To update the code or data: `git pull`, then build and run again. With
`DATA_OFFLINE=1`, new scenes in the database appear only after a rebuild.

## Option C — Render

`render.yaml` in the repository root sets everything up. It uses the
*Standard* plan (2 GB RAM, 1 CPU): the 512 MB plans, including the free
one, are below the ≈ 670 MB the example job needs, and free services cannot
attach a disk. Check Render's current prices before you start.

Instead of baking the database into the image, Render downloads scenes when
a job first needs them and keeps them on a 10 GB persistent disk, so each
scene is downloaded only once. Results also live on that disk.

1. Sign in at render.com with GitHub and allow Render to read the
   `DeltaSAT-` repository.
2. **New → Blueprint** → choose `DeltaSAT-` → Render reads `render.yaml`.
3. When asked for `GITHUB_TOKEN`, paste a GitHub fine-grained token with
   read-only access to public repositories, then **Apply**.
4. Wait for the first deploy (the log ends with `Uvicorn running on
   http://0.0.0.0:10000`), then open
   `https://deltasat.onrender.com/toolkit.html` (Render shows the exact
   address at the top of the service page).
5. Optional, so the first visitors don't wait for downloads: open the
   service's **Shell** tab and run
   `cd /home/user/app/demo && python prefetch_data.py`.

Every push to `main` on GitHub redeploys the site automatically. With a disk
attached, Render runs one instance and the site is briefly offline during
each deploy.

## Option D — Oracle Cloud Always Free (Ubuntu server)

`deploy/oracle-setup.sh` installs everything on a fresh Ubuntu server:
Docker, DeltaSAT, the Caddy web server (automatic HTTPS when you give it a
domain) and the satellite database (downloaded once, in the background,
into `/opt/deltasat-data`).

1. Create an Always Free *VM.Standard.A1.Flex* instance (Ubuntu 24.04,
   2 OCPU, 12 GB) with a public IP address.
2. In its subnet's security list, add ingress rules for TCP ports 80 and
   443 from `0.0.0.0/0`.
3. Connect with SSH and run:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/NTahsin/DeltaSAT-/main/deploy/oracle-setup.sh -o setup.sh
   sudo bash setup.sh            # or: sudo bash setup.sh your.domain.org
   ```

4. Open `http://<public-ip>/toolkit.html`.

Run the same command again to update to the latest code on GitHub; the data
are kept. Useful commands: `sudo docker logs deltasat` (server log),
`sudo tail -f /opt/deltasat-data/prefetch.log` (database download). To
repeat a failed database download, delete
`/opt/deltasat-data/.prefetch_started` and run the script again.

## Settings (environment variables)

| Variable | Default in image | Meaning |
|---|---|---|
| `MAX_CONCURRENT_JOBS` | 1 | Jobs running at the same time. Raise only if memory allows |
| `MAX_QUEUED_JOBS` | 10 | Jobs allowed to wait; more get "server busy" |
| `JOB_TTL_HOURS` | 24 | Hours results stay downloadable |
| `MAX_ROI_KM2` | 0 (off) | Largest drawn area. When set, *Use whole region* is refused |
| `MAX_SEASONS` | 0 (off) | Longest year range per job |
| `DATA_OFFLINE` | 1 | 1 = cached database only; 0 = check GitHub and download what is missing |
| `CONTAINER_USER` | `user` | Build setting: `root` on Render so the server can write to the disk |
| `ALLOWED_ORIGINS` | `*` | Other websites allowed to call the API, comma-separated |
| `MOCK_MODE` | 0 | 1 = placeholder figures only |
| `GITHUB_TOKEN` | unset | Build secret used while downloading the database (and at run time with `DATA_OFFLINE=0`). Avoids GitHub's rate limit. Set it as a secret, never in a file |

## Measured load

All six analyses for the user manual's example (90.55–90.95° E,
22.55–22.95° N, 1996–1998, 20 fused scenes cached) finished in 68 s with a
peak of ≈ 670 MB of memory on 2 CPU cores. Larger areas and longer year
ranges were not tested. Before choosing a server size, run your largest
realistic job (whole region, 1996–2018) and watch its peak memory; if it is
too high, set `MAX_ROI_KM2` and/or `MAX_SEASONS`.

## Known limits

- Jobs are kept in memory: a restart loses running and finished jobs. The
  page then asks the visitor to run the analysis again.
- A running job cannot be cancelled; it uses its queue slot until it ends.
- Run exactly one worker (`--workers 1`); with more, a job started in one
  worker is unknown to the others.
