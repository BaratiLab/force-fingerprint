import os


def write(path, save):
    """Write `path` through `save(open_binary_file)` so that a reader never sees a half-written file: jobs that run in parallel share the cache
    folder, and one job re-writing an array or an embedding file while another loads it used to end in an EOFError. The file is written next to its
    destination under a name of its own and moved into place in one step."""
    tmp = f'{path}.{os.getpid()}.tmp'
    try:
        with open(tmp, 'wb') as f:
            save(f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
