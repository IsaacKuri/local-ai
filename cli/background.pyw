"""Windows runs this when you sign in, after `install.ps1 service install`. See localai_cli/winservice.py."""
from localai_cli.winservice import serve

serve()
