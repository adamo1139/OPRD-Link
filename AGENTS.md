# Training runs

Always stream training progress, metrics, and errors live to the launching
terminal, including runs started by a queue. When saving a log, tee the
same output to disk, flush promptly, and propagate worker failures.

# Rigga

The user runs commands on rigga. The assistant has no SSH access.
Do not attempt SSH connections or try keys. Test locally and provide
copyable commands for the user to run on the training host.
