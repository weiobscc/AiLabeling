import sys

from .envmanger import _cli

if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
