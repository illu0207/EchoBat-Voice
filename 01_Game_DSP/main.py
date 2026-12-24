"""Launch the EchoBat GUI or generate a reproducible experiment dataset."""

from argparse import ArgumentParser
from pathlib import Path
import multiprocessing
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'03_Gesture'))

# These workloads use small transforms and separate experiment processes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Use this PNG or JPEG as the initial source.")
    parser.add_argument("--mute", action="store_true", help="Disable optional game footsteps.")
    parser.add_argument("--offline", type=Path, metavar="WAV",
                        help="Start the clearly labelled Offline WAV Test with this recording.")
    parser.add_argument("--check-mic", action="store_true",
                        help="Open the default microphone and verify callbacks without saving samples.")
    parser.add_argument("--experiment", type=Path, metavar="DIR",
                        help="Run the controlled DSP experiments and write CSV/JSON to DIR.")
    parser.add_argument("--quick", action="store_true", help="Use the reduced experiment budget.")
    parser.add_argument("--only", help="Comma-separated experiments: detection,alignment,acoustics,latency.")
    parser.add_argument("--selftest", action="store_true", help="Verify packaged assets, detection and playback data.")
    parser.add_argument("--blind", action="store_true", help="Start a blind flight.")
    parser.add_argument("--listening-test", action="store_true", help="Collect an anonymous headphone test.")
    parser.add_argument("--playtest-survey", metavar="SESSION", help="Attach SUS and sound feedback to a session.")
    parser.add_argument("--sus", nargs=10, type=int, help="Ten SUS answers in standard order.")
    parser.add_argument("--ratings", nargs=3, type=int, help="Three sound-game ratings from 1 to 5.")
    parser.add_argument("--round", type=int, default=1, help="Study round for the survey, 1 or 2.")
    parser.add_argument("--profile", action="store_true", help="Save a cProfile of this run in user data.")
    args = parser.parse_args()
    if args.profile:
        import cProfile
        from echobat.resources import user_data
        folder = user_data()
        folder.mkdir(parents=True, exist_ok=True)
        profile = cProfile.Profile()
        profile.enable()
        try:
            run(args)
        finally:
            profile.disable()
            profile.dump_stats(folder/"echobat.prof")
    else:
        run(args)


def run(args):
    if args.check_mic:
        from time import monotonic, sleep
        from echobat.voice import Microphone
        mic = Microphone()
        print(f"Input devices: {len(mic.devices())}")
        if not mic.open():
            raise SystemExit(mic.status)
        try:
            stop = monotonic()+1.35
            blocks = 0
            while monotonic() < stop:
                sleep(.025)
                blocks += mic.queue.qsize()
                mic.poll(armed=False)
            complete = not mic.detector.calibrating
            print(f"{mic.status}\nCallback blocks: {blocks}\nCalibration complete: {complete}")
            if not blocks or not complete:
                raise SystemExit("The input stream did not deliver enough sample blocks.")
        finally:
            mic.close()
        return
    if args.experiment:
        from echobat.experiments.runner import run as experiments
        result = experiments(args.experiment, quick=args.quick,
                             only=[x.strip() for x in args.only.split(",") if x.strip()]
                             if args.only else None)
        print(f"Measurements saved to {args.experiment.resolve()}")
        if result["errors"]:
            raise SystemExit(str(result["errors"]))
        return
    if args.selftest:
        from echobat.selftest import run as verify
        verify()
        print("EchoBat self-test passed.")
        return
    if args.listening_test:
        from echobat.listening import run as listening_test
        listening_test()
        return
    if args.playtest_survey:
        from echobat.playtest import submit
        from echobat.resources import user_data
        if not args.sus or not args.ratings:
            raise SystemExit("Provide --sus and --ratings with a survey.")
        print(submit(user_data(), args.playtest_survey, args.sus, args.ratings, args.round))
        return
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from echobat.dsp.pulse import models
    models()  # keep the first scan free of model loading
    from night_dive import NightDive as VoiceApp
    try:
        app = VoiceApp(sound=not args.mute, offline=args.offline)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    if args.image and app.import_path(args.image):
        app.route("preview")
    if args.offline or args.blind:
        app.start(bool(args.offline), blind=args.blind)
    app.loop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        from datetime import datetime
        from traceback import format_exc
        from echobat.resources import user_data
        try:
            folder = user_data()
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/"crash.log").open("a", encoding="utf-8") as stream:
                stream.write(datetime.now().isoformat()+"\n"+format_exc()+"\n")
        except OSError:
            pass
        raise
