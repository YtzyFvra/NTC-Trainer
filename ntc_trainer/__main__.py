"""python -m ntc_trainer [gui|preview|...]"""

from __future__ import annotations

import sys


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "gui":
        from ntc_trainer.gui import main as gui_main

        return int(gui_main(argv[1:]))
    if argv and argv[0] == "preview":
        from ntc_trainer.preview import main as preview_main

        return int(preview_main(argv[1:]))
    from ntc_trainer.cli import main as cli_main

    return int(cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
