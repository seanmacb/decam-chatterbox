"""Command-line interface.

Subcommands
-----------
``serve``
    Consume the configured source (SCIMMA by default) and post about each
    notice.
``replay``
    Handle one or more saved notice files. ``--dry-run`` renders everything
    and prints the message without posting; this is the main development
    loop.
``strategy``
    Compute (and post) the observing strategy for a saved notice, whatever
    ``strategy.trigger`` says: the path for an event we decide by hand to
    trigger on.
``test-post``
    Send a short message to confirm Slack credentials and channel access.
``doctor``
    Report which capabilities are available and how to fix the missing ones.
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import Config, load_config

__all__ = ["main", "build_parser"]

logger = logging.getLogger("decam_chatterbox")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="decam-chatterbox",
        description="Low-latency Slack reporting of gravitational-wave alerts for DECam.",
    )
    parser.add_argument("-c", "--config", help="Path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true", help="Log at DEBUG level")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Consume the configured alert source (SCIMMA by default)")
    p_serve.add_argument(
        "--no-animation", action="store_true", help="Do not post the animated airmass map of night zero"
    )
    p_serve.add_argument(
        "--no-hosts", action="store_true", help="Do not rank and post host-galaxy candidates"
    )

    p_replay = sub.add_parser("replay", help="Handle one or more saved notice files")
    p_replay.add_argument("paths", nargs="+", help="Record files (.json or .avro)")
    p_replay.add_argument(
        "--dry-run",
        action="store_true",
        help="Render and print the message without posting to Slack",
    )
    p_replay.add_argument("--out-dir", help="Where to write the dark-hours plot and airmass animation")
    p_replay.add_argument(
        "--no-animation",
        action="store_true",
        help="Do not render and post the animated airmass map of night zero",
    )
    p_replay.add_argument(
        "--no-hosts", action="store_true", help="Do not rank and post host-galaxy candidates"
    )

    p_strategy = sub.add_parser(
        "strategy",
        help="Compute and post the observing strategy for a saved notice (regardless of strategy.trigger)",
    )
    p_strategy.add_argument("path", help="Record file (.json or .avro)")
    p_strategy.add_argument("--dry-run", action="store_true", help="Compute and save, but do not post")
    p_strategy.add_argument("--channel", help="Channel of the alert post to reply to (with --thread-ts)")
    p_strategy.add_argument("--thread-ts", help="Reply in this message's thread (the alert's own post)")
    p_strategy.add_argument(
        "--now",
        action="store_true",
        help="Plan from the current time rather than from when the notice was issued",
    )

    sub.add_parser("test-post", help="Post a test message to confirm Slack access")
    p_ping = sub.add_parser(
        "test-ping",
        help="Post a clearly-marked test that @-mentions the on-call team (this really notifies them)",
    )
    p_ping.add_argument(
        "--mention",
        action="append",
        metavar="ID",
        help="Mention this Slack ID (e.g. your own U0123ABCD) instead of slack.mention; repeatable",
    )
    p_ping.add_argument("--channel", help="Post here instead of slack.urgent_channel (or slack.channel)")
    p_ping.add_argument("-y", "--yes", action="store_true", help="Do not ask for confirmation")
    sub.add_parser("doctor", help="Report what works, what does not, and how to fix it")

    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # These are noisy at INFO and say nothing useful about our own work.
    #
    # Deliberately excludes "astropy": astropy installs its own Logger
    # subclass at import time and fails if a plain logger of that name
    # already exists, so calling getLogger("astropy") here would break
    # importing astropy.
    for noisy in ("matplotlib", "urllib3", "numexpr", "PIL", "fsspec", "healpy", "hop"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _cmd_serve(args: argparse.Namespace, config: Config) -> int:
    from .app import run_service

    try:
        handled = run_service(config, run_animation=not args.no_animation, run_hosts=not args.no_hosts)
    except Exception as exc:
        # run_service has already posted this to the channel; the operator
        # gets one line and a non-zero exit, not a traceback, since the
        # traceback is in the log with the rest of the context.
        print(f"Monitoring stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Handled {handled} record(s).")
    return 0


def _cmd_replay(args: argparse.Namespace, config: Config) -> int:
    from .app import process_notice
    from .ingest.decode import load_record_file
    from .slackbot.client import SlackPoster, render_blocks_as_text

    poster = SlackPoster(config, dry_run=args.dry_run)
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else None

    failures = 0
    pending = []
    for path in args.paths:
        print(f"\n{'=' * 72}\n{path}\n{'=' * 72}")
        try:
            record = load_record_file(path)
            report = process_notice(
                record,
                config,
                poster=poster,
                post=not args.dry_run,
                out_dir=out_dir,
                run_animation=not args.no_animation,
                run_hosts=not args.no_hosts,
            )
        except Exception as exc:
            logger.error("Failed on %s: %s", path, exc, exc_info=args.verbose)
            failures += 1
            continue

        if args.dry_run:
            print(render_blocks_as_text(report.blocks))

        print(f"Handled in {report.elapsed_s:.2f} s")
        for plot in report.plots:
            print(f"  plot: {plot}")
        for warning in report.warnings:
            print(f"  warning: {warning}")
        if report.posted is not None and report.posted.offline:
            print("  (offline: payload written instead of posted)")
        if report.has_background_work:
            pending.append(report)

    # The animation and host ranking run on daemon threads, so exiting now
    # would abandon them part-way: wait, and say what is being waited for.
    for report in pending:
        what = [
            name
            for name, thread in (
                ("the airmass animation", report.animation_thread),
                ("the host-galaxy ranking", report.hosts_thread),
            )
            if thread is not None and thread.is_alive()
        ]
        print(f"\nWaiting for {' and '.join(what)} of {report.trigger.superevent_id} to be posted.")
        report.wait_for_background()
        if report.animation is not None:
            print(f"  animation: {report.animation}")
        if report.hosts is not None:
            print(f"  hosts: {report.hosts.n_galaxies} {report.hosts.catalog} galaxies ranked")
        for warning in report.warnings:
            if "airmass animation" in warning or "host ranking" in warning:
                print(f"  warning: {warning}")

    return 1 if failures else 0


def _cmd_strategy(args: argparse.Namespace, config: Config) -> int:
    from astropy.time import Time

    from .ingest.decode import decode_notice, load_record_file
    from .slackbot.client import PostedMessage, SlackPoster
    from .strategy.run import run_strategy

    record = load_record_file(args.path)
    skymap_dir = Path(config.paths.work_dir).expanduser() / "skymaps"
    trigger = decode_notice(record, skymap_dir=skymap_dir)
    if trigger.localization is None:
        print(f"{trigger.superevent_id} ({trigger.alert_type}) has no usable localization.", file=sys.stderr)
        return 1
    poster = None if args.dry_run else SlackPoster(config)
    thread = None
    if args.thread_ts:
        thread = PostedMessage(channel=args.channel or config.slack.channel, ts=args.thread_ts)
    report = run_strategy(
        trigger, config, poster=poster, thread=thread, start=Time.now() if args.now else None
    )

    print(f"Strategy for {trigger.superevent_id} ({trigger.alert_type}) in {report.elapsed_s:.1f} s")
    if report.plan is not None:
        print(
            f"  {report.plan.n_pointings} pointings covering {report.plan.region_prob_covered:.1%} of the "
            f"probability and {report.plan.region_area_covered:.1%} of the area of the "
            f"{report.plan.credible_level:.0%} region"
        )
    for path in report.files + report.plots:
        print(f"  wrote: {path}")
    for warning in report.warnings:
        print(f"  warning: {warning}")
    return 1 if report.plan is None else 0


def _cmd_test_post(args: argparse.Namespace, config: Config) -> int:
    from .slackbot.client import SlackPoster

    poster = SlackPoster(config)
    blocks = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": ":wave: *decam-chatterbox test post* -- if you can read this, credentials and "
                "channel access are working.",
            },
        }
    ]
    posted = poster.post(blocks, "decam-chatterbox test post", label="test_post")
    if posted.offline:
        print(
            f"Offline: {config.slack.bot_token_env} is not set, so nothing was sent. "
            f"Payload written under {poster.output_dir}."
        )
        return 1
    print(f"Posted to {posted.channel} (ts={posted.ts}).")
    return 0


def _cmd_test_ping(args: argparse.Namespace, config: Config) -> int:
    from .slackbot.client import SlackPoster, normalize_mention

    entries = list(args.mention) if args.mention else list(config.slack.mention)
    if not entries:
        print(
            "Nothing to ping: slack.mention is empty. Set it in config.yaml (e.g. "
            '["S01ABCDEF"] for a user group), or pass --mention with your own Slack ID '
            "to rehearse.",
            file=sys.stderr,
        )
        return 2
    try:
        config.slack.mention = [normalize_mention(entry) for entry in entries]
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    channel = args.channel or config.slack.urgent_channel or config.slack.channel
    tags = " ".join(f"<{m}>" for m in config.slack.mention)
    print(f"This will post to {channel} and notify: {', '.join(config.slack.mention)}")
    if not args.yes and config.slack_token is not None:
        if input("Send it? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled; nothing was sent.")
            return 1

    sent_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    blocks = [
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": ":rotating_light: *TEST: decam-chatterbox on-call ping*\n"
                "This only checks that the on-call notification works. *No action is needed.* "
                "If you were notified, `slack.mention` is set up correctly.",
            },
        },
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": f"Sent by `decam-chatterbox test-ping` at {sent_at}"}],
        },
    ]
    poster = SlackPoster(config)
    posted = poster.post(
        blocks,
        "TEST: decam-chatterbox on-call ping (no action needed)",
        channel=channel,
        mention=True,
        label="test_ping",
    )
    if posted.offline:
        print(
            f"Offline: {config.slack.bot_token_env} is not set, so nothing was sent. "
            f"Payload ({tags}) written under {poster.output_dir}."
        )
        return 1
    print(f"Posted to {posted.channel} (ts={posted.ts}). Check that {tags} was actually notified.")
    return 0


def _cmd_doctor(args: argparse.Namespace, config: Config) -> int:
    from .doctor import diagnose, format_report

    checks = diagnose(config)
    print(format_report(checks))
    return 1 if any(not c.ok and c.fatal for c in checks) else 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``decam-chatterbox`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        config = load_config(args.config)
    except Exception as exc:
        print(f"Could not load configuration: {exc}", file=sys.stderr)
        return 2

    handlers = {
        "serve": _cmd_serve,
        "replay": _cmd_replay,
        "strategy": _cmd_strategy,
        "test-post": _cmd_test_post,
        "test-ping": _cmd_test_ping,
        "doctor": _cmd_doctor,
    }
    return handlers[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())
