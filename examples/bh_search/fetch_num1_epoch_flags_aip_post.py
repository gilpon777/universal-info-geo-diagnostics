#!/usr/bin/env python3
"""AIP async (UWS) POST trial of gaiadr4.nss_epoch_flags for #1.
One job only; poll gently; on 429/503/maintenance record and stop.

Prepared 2026-12-08 for option (a) of the epoch-retrieval choice
presented to the user that morning. NOT run yet: the user picks
(a)/(b)/(c) first; run only on an explicit (a).

Background (grounded):
- AIP sync GET (fetch_num1_epoch_flags_aip.py) returned the AIP
  maintenance HTML on 2026-12-05, saved in
  dr4_data/nss_epoch_flags_num1_aip.json (retrieved_at
  2026-12-05T09:00:48+09:00, 651 chars of HTML).
- On 2026-12-08 morning the AIP query screen was confirmed working
  and gaiadr4.nss_epoch_flags exists with all 11 required columns,
  but the sync GET entry still shows maintenance. Hence this async
  POST route, mirroring fetch_num1_epoch_flags_async.py (ARI).
- SELECT * is deliberate: it fetches all 11 columns without
  inventing column names beyond the six already used in the GET
  script (source_id, solution_type, transit_id, rv_used, al_used,
  g_used). No rv_used condition in ADQL: both typed forms failed
  at ARI (rv_used = 1 rejected by Postgres; rv_used = true
  rejected by the ADQL parser); filter locally after retrieval.
- The async endpoint path /tap/async is the standard TAP/UWS path
  as used for ARI; it is UNVERIFIED for AIP until this script runs.
  A 404/maintenance response is a recorded stop, not a retry.
"""
import datetime, json, time, urllib.parse, urllib.request, urllib.error

BASE = "https://gaia.aip.de/tap/async"
SRC = "4373996966286538240"
Q = ("SELECT * FROM gaiadr4.nss_epoch_flags "
     f"WHERE source_id = {SRC}")


def req(url, data=None):
    r = urllib.request.Request(
        url, data=data, headers={"User-Agent": "muse-epoch"})
    return urllib.request.urlopen(r, timeout=120)


def record_failure(stage, detail):
    out = {"query": Q, "endpoint": "AIP-async-POST",
           "retrieved_at": datetime.datetime.now(
               datetime.timezone(datetime.timedelta(hours=9))
           ).isoformat(),
           "status": "failed", "stage": stage, "detail": str(detail)}
    with open("dr4_data/nss_epoch_flags_num1_aip_post_attempt.json",
              "w") as f:
        json.dump(out, f)
    print(f"{stage}: {detail} (stop; attempt recorded)")


def main():
    body = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
         "QUERY": Q}).encode()
    try:
        with req(BASE, data=body) as r:
            job_url = r.geturl()
    except urllib.error.HTTPError as e:
        record_failure("submit", f"HTTP {e.code}")
        return
    except Exception as e:  # noqa: BLE001
        record_failure("submit", f"{type(e).__name__}: {e}")
        return
    print("job:", job_url)
    with open("dr4_data/aip_async_job_url.txt", "w") as f:
        f.write(job_url + "\n")
    try:
        with req(job_url + "/phase", data=b"PHASE=RUN"):
            pass
    except urllib.error.HTTPError as e:
        record_failure("run", f"HTTP {e.code}")
        return
    for i in range(30):
        time.sleep(20)
        try:
            with req(job_url + "/phase") as r:
                phase = r.read().decode().strip()
        except urllib.error.HTTPError as e:
            record_failure("phase", f"HTTP {e.code}")
            return
        print(f"[{i}] phase: {phase}")
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            record_failure("phase", f"job {phase}")
            return
    else:
        record_failure("poll",
                       "still running after 10 min polling window")
        return
    try:
        with req(job_url + "/results/result") as r:
            text = r.read().decode()
    except urllib.error.HTTPError as e:
        record_failure("result", f"HTTP {e.code}")
        return
    if text.lstrip().startswith("<!"):
        record_failure("result", "maintenance HTML returned")
        return
    lines = [ln for ln in text.strip().splitlines() if ln]
    out = {"query": Q, "endpoint": "AIP-async-POST", "job_url": job_url,
           "retrieved_at": datetime.datetime.now(
               datetime.timezone(datetime.timedelta(hours=9))
           ).isoformat(),
           "n_lines_incl_header": len(lines), "csv": text}
    with open("dr4_data/nss_epoch_flags_num1_aip_post.json", "w") as f:
        json.dump(out, f)
    print(f"lines (incl. header): {len(lines)}")
    print(lines[0] if lines else "EMPTY")


if __name__ == "__main__":
    main()
