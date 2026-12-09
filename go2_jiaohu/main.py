"""Common UI entry: interaction/inspection dashboard, with a legacy fallback.

Use scripts/run_ui.sh to load the deployment environment and share the UI lock.
--preview never imports robot/camera backends; --legacy-ui opens the previous UI.
"""
import sys


def main():
    if "--legacy-ui" in sys.argv[1:]:
        sys.argv = [arg for arg in sys.argv if arg != "--legacy-ui"]
        from legacy_ui import main as run
    else:
        from scene_ui import main as run
    return run()


if __name__ == "__main__":
    sys.exit(main())
