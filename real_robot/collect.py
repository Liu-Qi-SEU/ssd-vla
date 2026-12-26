#!/usr/bin/env python3
"""双 Piper 通用示教采集入口。"""

import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    from tools.collection import main as collect

    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
