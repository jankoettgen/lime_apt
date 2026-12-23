"""Entry script of the frozen program (`lime.spec`): PyInstaller needs a script, not a module."""

from lime_apt.app.main import main

if __name__ == "__main__":
    main()
