"""python -m sluice        starts the gateway
python -m sluice key    makes a key for a team"""

import hashlib
import os
import secrets
import sys

import uvicorn

from .config import ConfigError, load

if sys.argv[1:] == ["key"]:
    key = f"sluice-{secrets.token_urlsafe(32)}"
    print(f"Give this to the team, it is not stored anywhere:\n  {key}\n")
    print(f'Put this in sluice.toml:\n  sha256 = "{hashlib.sha256(key.encode()).hexdigest()}"')
elif sys.argv[1:]:
    sys.exit(__doc__)
else:
    try:
        load(os.environ.get("SLUICE_CONFIG", "sluice.toml"))
    except ConfigError as error:
        sys.exit(f"sluice: {error}")
    uvicorn.run(
        "sluice.app:create_app",
        factory=True,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        access_log=False,
        timeout_graceful_shutdown=30,
    )
