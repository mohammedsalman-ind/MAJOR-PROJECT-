# Security

## Reporting

Email **namangupta27072004@gmail.com**. Please do not open a public issue for
anything exploitable.

Expect a reply within a few days. This is a two-person research project, not a
staffed product, so there is no formal SLA.

## What this software is

A local analysis tool. It has **no authentication, no user accounts and no
database**, and that is a deliberate scope decision rather than an oversight —
there is nothing to log in to and nothing stored between runs.

It is intended to run on `localhost` or behind a deployment you control. It is
not hardened for exposure to the open internet.

## Known limits, stated rather than discovered

These are design consequences, not bugs. Reports of them are welcome but will be
closed as documented behaviour.

- **No authentication or rate limiting.** Anyone who can reach the port can
  submit an analysis job. Uploads are capped at 600 MB (`WW_MAX_UPLOAD_MB`) and
  jobs run one at a time, which bounds abuse but does not prevent it.
- **Uploads are written to a temp directory** and deleted when the job finishes.
  A crash between the two can leave a file behind.
- **Jobs are held in memory**, so a restart drops them. Job IDs are random
  12-hex-character strings and are not access-controlled: anyone with an ID can
  read that result.
- **The embedding cache is keyed by content hash** and persists on disk. It
  holds numeric vectors, never images.

## Things deliberately made safe

- **Frame paths are resolved and checked against the frames root** before any
  file is opened, so `../` in a race tag or filename cannot read arbitrary files
  (`backend/routers/races.py`).
- **No credentials in the codebase.** The publishing scripts never handle your
  Hugging Face token — they rely on `hf auth login` having stored it, and refuse
  to run if it has not.
- **`scripts/push_private.py` cannot create a public repository.**
  `private=True` is hardcoded with no argument that overrides it, and visibility
  is re-asserted on every run before any upload.

## Data

Do not commit or publish anything under `data/raw`, `data/frames` or
`data/rscd_sample`. See `LICENSE` for why. If you believe something in a public
repository or Hugging Face repo should not be there, the email above is the
fastest route.
