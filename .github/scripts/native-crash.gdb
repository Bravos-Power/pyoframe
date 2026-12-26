set pagination off
set print thread-events off

python
import gdb

def run_gdb_command(command):
    try:
        gdb.execute(command)
    except (gdb.error, gdb.MemoryError) as error:
        print(f"Could not run GDB command {command!r}: {error}")


def save_native_crash_diagnostics(event):
    if not isinstance(event, gdb.SignalEvent) or event.stop_signal not in ("SIGSEGV", "SIGILL"):
        return
    print("Native signal received: " + event.stop_signal)
    run_gdb_command("thread apply all bt full")
    run_gdb_command("generate-core-file /tmp/pyoframe-native-crash.core")
    run_gdb_command("info registers")
    run_gdb_command("x/8i $pc")

gdb.events.stop.connect(save_native_crash_diagnostics)
end

run
