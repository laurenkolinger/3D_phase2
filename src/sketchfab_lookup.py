"""
Module: sketchfab_lookup.py
Purpose: Confirm a Sketchfab upload's own page link (uid and URL) by GET /me/models, under an
    ordinary Python, never Metashape's: Metashape's own embedded Python has no ssl module, so
    urllib cannot open an https:// URL from inside it ("unknown url type: https", found running
    the merged feature for real against Lauren's own Sketchfab account). sketchfab_copy.py's own
    publishData call already waited for Sketchfab's processing to finish before it returned, so
    by the time any caller here runs, the model exists on the account; this module only waits for
    the account's own model list to catch up with it.
Inputs: the Sketchfab API token (never logged, never written to a file by this module), the
    title (or titles; see candidate_titles) published under, and the UTC instant to float the
    search on (created_after_from_uploaded_at, from the AST sketchfab_uploaded_at fact every
    caller already has).
Outputs: {"uid", ...} of the matching model, or SketchfabCopyError naming why none was found.

candidate_titles and find_uploaded_model_trying_titles (review, T20261107): the title a survey
was actually published under changed, since 53098d8, from its own readable_id to a human one
(sketchfab_metadata.build_title); every caller that does not already know the exact title a
survey went up under (sketchfab_copy.py's own sketchfab_title, carried since this review) tries
the current human title first, then readable_id, so a survey published either before or after
that change is still found.
Environment: runs under an ordinary Python (tools/sketchfab_publish.py, directly; src/run_phase2.py,
    after step 2's Metashape child has already exited), never inside Metashape. Pure standard
    library (urllib, json, time), so it needs nothing this project does not already carry.

Three callers, each bounded to SKETCHFAB_LOOKUP_TIMEOUT_S (a couple of minutes), never a wait for
Sketchfab's own processing (that already happened inside publishData):
  - tools/sketchfab_publish.py's process_survey, right after its Metashape subprocess exits
    having published.
  - src/run_phase2.py's Run.tally, for each survey that turn's Metashape child published, before
    the registry facts are written; best effort, a note on failure, never holding a card (the
    Metashape child that did the work has already exited by the time this runs).
  - tools/sketchfab_publish.py's --resolve-links, for a survey some earlier run published but
    whose link was never confirmed; no Metashape run at all.

Also carries the two PATCH calls --update-metadata and a fresh publish make once a model's uid
is known: patch_model_metadata (name, description, tags, PATCH /v3/models/{uid}) and
patch_model_options (shading, background colour, orientation, PATCH /v3/models/{uid}/options),
both from Sketchfab's own documented swagger (docs.sketchfab.com/data-api/v3/swagger.json), for
the identical ssl reason the lookup itself lives here and never in sketchfab_copy.py.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from typing import Optional
from datetime import datetime, timezone

import sketchfab_metadata
from sketchfab_copy import SketchfabCopyError

# -- the Sketchfab REST API (urllib, standard library only) -------------------------------------
SKETCHFAB_API_BASE = "https://api.sketchfab.com/v3"
SKETCHFAB_ME_MODELS_URL = SKETCHFAB_API_BASE + "/me/models"
SKETCHFAB_MODEL_URL = SKETCHFAB_API_BASE + "/models/{uid}"
SKETCHFAB_MODEL_OPTIONS_URL = SKETCHFAB_API_BASE + "/models/{uid}/options"
SKETCHFAB_PAGE_URL = "https://sketchfab.com/3d-models/{uid}"
SKETCHFAB_REQUEST_TIMEOUT_S = 30
HTTP_UNAUTHORIZED = 401
SHADING_SHADELESS = "shadeless"  # the only shading value this platform ever sets
# Review D4 and Note D: Metashape's own publishData already waits for Sketchfab's processing to
# finish before it returns (its uploader polls status/processing itself and prints "Model is
# uploaded to" with the URL), so this lookup only allows for the account's model list to catch up
# with an upload that has already finished; it is not, and must never become, a wait for
# Sketchfab's processing. "A couple of minutes at most" (the review's words), never the 30
# minutes a full processing wait could take, so a caller never holds a card for one.
SKETCHFAB_LOOKUP_TIMEOUT_S = 120
SKETCHFAB_LOOKUP_POLL_S = 10
SKETCHFAB_LOOKUP_MAX_PAGES = 20          # bounds one search sweep even if the account has many models


def now_utc_iso() -> str:
    """The current time in UTC, ISO 8601 with no offset (2026-04-22T18:35:02): Sketchfab's own
    createdAt format (review R2), never an AST string's -04:00 offset.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def created_after_from_uploaded_at(uploaded_at_ast: str) -> str:
    """now_utc_iso()'s own format, converted from an AST ISO timestamp with its own offset
    (sketchfab_copy.now_ast_iso()'s own format, the sketchfab_uploaded_at fact every caller here
    already has).

    The created_after floor a lookup needs is the moment publishData was called, not whenever
    the lookup itself later runs (which could be run_phase2.py's own tally step, well after that
    survey's Metashape child exited, or tools/sketchfab_publish.py's --resolve-links, possibly
    hours or days later); using "now" instead would risk floor creeping past the upload's own
    real createdAt. The result must be UTC, compared lexically against Sketchfab's own createdAt
    (review R2): an AST string there reads as hours earlier than it really is, and a genuinely
    older model of the same title could pass the floor.

    Raises:
        SketchfabCopyError: when `uploaded_at_ast` is not a valid ISO timestamp.
    """
    try:
        moment = datetime.fromisoformat(uploaded_at_ast)
    except (TypeError, ValueError) as exc:
        raise SketchfabCopyError(f"{uploaded_at_ast!r} is not a valid sketchfab_uploaded_at timestamp") from exc
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _api_get(url: str, token: str, opener=None) -> dict:
    """GET url with the Sketchfab token, parsed as JSON.

    Parameters:
        opener: urllib.request.urlopen by default; tests pass a stub.
    Raises:
        SketchfabCopyError: naming the status code (401 phrased as a bad
            token) or the network error.
    """
    opener = opener or urllib.request.urlopen
    request = urllib.request.Request(url, headers={"Authorization": f"Token {token}"})
    try:
        with opener(request, timeout=SKETCHFAB_REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == HTTP_UNAUTHORIZED:
            raise SketchfabCopyError("Sketchfab refused the token (401 unauthorized); check the keyring entry "
                                      "sketchfab_token") from exc
        raise SketchfabCopyError(f"Sketchfab's API answered {exc.code} for {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SketchfabCopyError(f"Sketchfab's API could not be reached at {url}: {exc.reason}") from exc
    except ValueError as exc:
        raise SketchfabCopyError(f"Sketchfab's API answer for {url} is not valid JSON: {exc}") from exc


def _newest_match(url: str, token: str, title: str, created_after: str, opener) -> Optional[dict]:
    """The newest model named exactly `title`, created at or after `created_after`, across every
    page of GET /me/models (following "next" until it is exhausted or SKETCHFAB_LOOKUP_MAX_PAGES
    is reached); None when no page holds one.

    Paging, rather than trusting the first page to be newest-first, and the created_after floor
    together keep this from picking an older model of the same title in an account that already
    has one (review D4: "after a --force rerun it can pick the older model of the same title").
    `created_after` and Sketchfab's own `createdAt` are compared as plain text, so both must be
    the same timezone, UTC (review R2): callers pass now_utc_iso() or
    created_after_from_uploaded_at(), never an AST string, or an AST string reads as hours
    earlier than it really is and a genuinely older model passes the floor.
    """
    best = None
    for _page in range(SKETCHFAB_LOOKUP_MAX_PAGES):
        if not url:
            break
        data = _api_get(url, token, opener)
        for model in data.get("results") or []:
            if not isinstance(model, dict) or model.get("name") != title:
                continue
            created = str(model.get("createdAt") or "")
            if created < created_after:
                continue
            if best is None or created > str(best.get("createdAt") or ""):
                best = model
        url = data.get("next")
    return best


def find_uploaded_model(token: str, title: str, created_after: str = "", opener=None, sleep=None,
                        timeout_s: float = SKETCHFAB_LOOKUP_TIMEOUT_S,
                        poll_interval_s: float = SKETCHFAB_LOOKUP_POLL_S) -> dict:
    """The account's model named exactly `title`, created at or after `created_after`, just after
    publishData returned.

    A bounded lookup, a couple of minutes at most (review D4): Metashape's own publishData call
    already waits for Sketchfab's processing to finish before it returns, so this only allows for
    the account's own model list to catch up with an upload that has, by this point, already
    finished; it is never a wait for Sketchfab's processing itself (see SKETCHFAB_LOOKUP_TIMEOUT_S).

    Parameters:
        created_after: a UTC ISO timestamp with no offset, string-sortable against Sketchfab's
            own createdAt (now_utc_iso() or created_after_from_uploaded_at(), review R2, never an
            AST string); a model named `title` but created earlier than this is never matched,
            which is what keeps a republish from picking an older model of the same name.
        opener: urllib.request.urlopen by default; tests pass a stub.
        sleep: time.sleep by default; tests pass a stub.

    Raises:
        SketchfabCopyError: when the API cannot be reached, or no sufficiently new model named
            `title` is found within `timeout_s`.
    """
    sleep = sleep or time.sleep
    deadline = time.monotonic() + timeout_s
    while True:
        found = _newest_match(SKETCHFAB_ME_MODELS_URL, token, title, created_after, opener)
        if found is not None:
            return found
        if time.monotonic() >= deadline:
            raise SketchfabCopyError(f"no Sketchfab model named {title!r} created at or after "
                                     f"{created_after} was found within {timeout_s:.0f} seconds")
        sleep(poll_interval_s)


def candidate_titles(readable_id: str, recorded_title: Optional[str], site_names: dict) -> list:
    """Titles to search Sketchfab for, in the order they should actually be tried, each only
    once even if two of them happen to be equal.

    Review (T20261107): every lookup here once searched by readable_id alone, which stopped
    finding a survey the moment publishData itself started taking a human title
    (sketchfab_metadata.build_title) instead, since 53098d8; three surveys published after that
    change (FLC_T5_2024ann, FLC_T5_2025_pbl, FLC_T6_2024ann) went stuck at "link pending" for
    exactly this reason. The order:

    When recorded_title is known (sketchfab_copy.py's own sketchfab_title, carried in the result
    and the registry's sketchfab_title fact since this review), it is the only candidate: it is
    the exact title this survey was actually published under, so there is nothing left to guess.

    Otherwise, in order:

    1. The current human title (sketchfab_metadata.build_title), for a survey published after
       53098d8 whose recorded title this caller does not have to hand.
    2. readable_id itself, the title every publish used before 53098d8.
    """
    if recorded_title:
        return [recorded_title]
    human_title = sketchfab_metadata.build_title(readable_id, site_names)
    return [human_title] if human_title == readable_id else [human_title, readable_id]


def find_uploaded_model_trying_titles(token: str, titles: list, created_after: str = "", opener=None,
                                      sleep=None, timeout_s: float = SKETCHFAB_LOOKUP_TIMEOUT_S,
                                      poll_interval_s: float = SKETCHFAB_LOOKUP_POLL_S) -> tuple:
    """(found, matched_title): find_uploaded_model for the first of `titles` that matches, in
    order (candidate_titles's own order: the recorded title, then the human one, then
    readable_id), so a caller never has to decide in advance which title a survey actually went
    up under, and matched_title (never assumed to be titles[0]) names which one actually worked,
    to record as the survey's own sketchfab_title fact.

    Each candidate gets find_uploaded_model's own full timeout_s, so the worst case (a survey
    found under none of them) can take titles-many times as long as a single lookup; this is
    accepted because every real case tried so far matches on the first or second candidate, and
    this lookup is already best effort, never holding a card for the turn or the tool that calls
    it.

    Raises:
        SketchfabCopyError: naming every title tried, when none of them match within their own
            timeout_s.
    """
    tried = []
    last_exc = None
    for title in titles:
        try:
            found = find_uploaded_model(token, title, created_after=created_after, opener=opener, sleep=sleep,
                                        timeout_s=timeout_s, poll_interval_s=poll_interval_s)
            return found, title
        except SketchfabCopyError as exc:
            tried.append(title)
            last_exc = exc
    raise SketchfabCopyError(f"no Sketchfab model found under any of {tried!r}: {last_exc}")


# -- PATCHing an already-published model: metadata, then viewer options -------------------------

def _multipart_body(fields: dict) -> tuple:
    """(body bytes, Content-Type header value) of `fields` as multipart/form-data.

    A plain string, int or float value becomes one form field; a list or tuple value becomes one
    field per item, under the same name (Sketchfab's own collectionFormat: multi for tags, PATCH
    /v3/models/{uid}'s own swagger entry).
    """
    boundary = uuid.uuid4().hex
    lines = []
    for name, value in fields.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        for one in values:
            lines.append(f"--{boundary}")
            lines.append(f'Content-Disposition: form-data; name="{name}"')
            lines.append("")
            lines.append(str(one))
    lines.append(f"--{boundary}--")
    lines.append("")
    return "\r\n".join(lines).encode("utf-8"), f"multipart/form-data; boundary={boundary}"


def _api_patch(url: str, token: str, fields: dict, opener=None) -> None:
    """PATCH url with `fields` (see _multipart_body) and the Sketchfab token.

    Parameters:
        opener: urllib.request.urlopen by default; tests pass a stub.
    Raises:
        SketchfabCopyError: naming the status code (401 phrased as a bad
            token) or the network error.
    """
    opener = opener or urllib.request.urlopen
    body, content_type = _multipart_body(fields)
    request = urllib.request.Request(url, data=body, method="PATCH",
                                      headers={"Authorization": f"Token {token}", "Content-Type": content_type})
    try:
        with opener(request, timeout=SKETCHFAB_REQUEST_TIMEOUT_S) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == HTTP_UNAUTHORIZED:
            raise SketchfabCopyError("Sketchfab refused the token (401 unauthorized); check the keyring entry "
                                      "sketchfab_token") from exc
        raise SketchfabCopyError(f"Sketchfab's API answered {exc.code} for {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SketchfabCopyError(f"Sketchfab's API could not be reached at {url}: {exc.reason}") from exc


def patch_model_metadata(token: str, uid: str, title: str, description: str, tags: list, opener=None) -> None:
    """PATCH name, description and tags onto the already-published model `uid`.

    Sketchfab's own caps (its swagger entry for this endpoint): name at most 48 characters,
    description at most 1024; both are enforced upstream, by sketchfab_metadata.build_title and
    build_description, never here.
    """
    _api_patch(SKETCHFAB_MODEL_URL.format(uid=uid), token,
              {"name": title, "description": description, "tags": list(tags)}, opener=opener)


def patch_model_options(token: str, uid: str, *, shading: Optional[str] = None,
                        background: Optional[dict] = None, orientation: Optional[dict] = None,
                        opener=None) -> None:
    """PATCH viewer options onto the already-published model `uid`: shading, a background colour,
    and, only when given, an orientation. Each of the three is sent only when its own argument is
    not None, so applying orientation alone on a later call never also resets shading or
    background to Sketchfab's own default; a call with nothing to send makes no request at all.

    Parameters:
        background: {"color": "#rrggbb"} (the option's own swagger shape), sent as its JSON text.
        orientation: {"axis": [x, y, z], "angle": degrees}, a rotation about that axis in degrees
            (the option's own swagger shape), sent as its JSON text; Sketchfab's own viewer has no
            separate camera-angle setting, so this is the only way to change the apparent angle
            under its fixed default camera.
    """
    fields = {}
    if shading is not None:
        fields["shading"] = shading
    if background is not None:
        fields["background"] = json.dumps(background)
    if orientation is not None:
        fields["orientation"] = json.dumps(orientation)
    if not fields:
        return
    _api_patch(SKETCHFAB_MODEL_OPTIONS_URL.format(uid=uid), token, fields, opener=opener)
