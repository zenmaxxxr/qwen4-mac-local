"""For all tests: a test server must not look up its own name.

Python's HTTPServer asks for the full name of 127.0.0.1 when it starts. On a GitHub Mac with
setup-python that takes 35 s, for every server a test starts.
"""

import socket

socket.getfqdn = lambda name="": name
