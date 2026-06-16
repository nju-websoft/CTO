import subprocess
from dataclasses import dataclass
import re
import platform
import faulthandler
from typing import *

@dataclass
class CommandResult:
    returncode: int
    stdout: str = ''
    stderr: str = ''
    error: str = None
    
class BaseExecutor():
    def __init__(self):
        self.timeout = 5
    
    def run_command(self, command):
        try:
            result = subprocess.run(
                command,
                timeout=self.timeout,
                capture_output=True,
                text=True
            )
            return CommandResult(
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
                error=None
            )

        except subprocess.TimeoutExpired:
            return CommandResult(
                stdout=None,
                stderr=None,
                returncode=-1,
                error="TimeOut Expired Error."
            )

        except Exception as e:
            return CommandResult(
                stdout=None,
                stderr=None,
                returncode=-1,
                error=f"Unknown Error: {str(e)}"
            )
    
    def compile(self, file_path):
        return CommandResult(returncode=0)
    
    def execution(self, file_path):
        raise NotImplementedError("Subclasses must implement this method.")
    
    def parse_exec_info_for_transcoder(self, compile_info, exec_info=None):
        if compile_info and compile_info.returncode != 0:
            return {
                'exec_result': 'failed: compile error',
                'exec_info': compile_info.stderr
            }
        
        
        exec_result = 'failed: unknown error'
        info = ''
        
        if exec_info.returncode == 0:
            log_ret = re.findall(r"#Results:\s?\d+,\s?\d+\n?", exec_info.stdout)

            if len(log_ret) > 0:
                act, tal = log_ret[0].replace("#Results:", "").split(",")
                if int(act.strip()) == int(tal.strip()):
                    exec_result = 'passed'
                    info = exec_info.stdout
                
                else:
                    exec_result = 'failed: wrong answer'
                    info = f'correct: {act}, total: {tal}'
        
            else:
                exec_result = 'failed: wrong answer'
                info = f'correct: 0'
        
        elif exec_info.returncode == 1:
            exec_result = 'failed: compile error'
            info = exec_info.stderr
        
        elif exec_info.returncode == -1:
            exec_result = 'failed: time limit exceeded'
            info = exec_info.error
        
        return {
            'exec_result': exec_result,
            'exec_info': info
        }
        
        
    def parse_exec_info(self, compile_info=None, exec_info=None):
        if compile_info and compile_info.returncode == 1:
            return {
            'exec_result': 'failed: compile error',
            'exec_info': compile_info.stderr
        }

        exec_result = 'failed: unknown error'
        info = ''
        if exec_info:
            if exec_info.returncode == 0:
                exec_result = 'passed'
                info = exec_info.stdout
            elif exec_info.returncode == 1:
                if "AssertionError" in exec_info.stderr: # for java/python
                    exec_result = 'failed: wrong answer'
                elif 'SyntaxError' in exec_info.stderr:
                    exec_result = 'failed: compile error'
                else:
                    exec_result = f"failed: {exec_info.stderr}"
                info = exec_info.stderr
            elif exec_info.returncode == -1:
                if "TimeOut" in exec_info.error:
                    exec_result = 'failed: time limit exceeded'
                info = exec_info.stderr
            elif exec_info.returncode == -6: # for cpp
                exec_result = 'failed: wrong answer'
                info = exec_info.stderr
        return {
            'exec_result': exec_result,
            'exec_info': info
        }


def reliability_guard(maximum_memory_bytes: Optional[int] = None):
    """
    This disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)

    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the 
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """

    if maximum_memory_bytes is not None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == 'Darwin':
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins
    builtins.exit = None
    builtins.quit = None

    import os
    # os.environ['OMP_NUM_THREADS'] = '1'

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess
    subprocess.Popen = None  # type: ignore

    __builtins__['help'] = None

    import sys
    sys.modules['ipdb'] = None
    sys.modules['joblib'] = None
    sys.modules['resource'] = None
    sys.modules['psutil'] = None
    sys.modules['tkinter'] = None