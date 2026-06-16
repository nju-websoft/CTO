from typing import Iterable, Dict
import json
import os
import subprocess
import shutil
import black
from io import BytesIO
import tokenize
import tree_sitter_java as tsjava
import tree_sitter_python as tspython
import tree_sitter_cpp as tscpp
from tree_sitter import Language, Parser
import re
def stream_jsonl(filename: str) -> Iterable[Dict]:
    """
    Parses each jsonl line and yields it as a dictionary
    """
    with open(filename, "r") as fp:
        for line in fp:
            if any(not x.isspace() for x in line):
                yield json.loads(line)

def write_jsonl(filename: str, data: Iterable[Dict], append: bool = False):
    """
    Writes an iterable of dictionaries to jsonl
    """
    if append:
        mode = 'ab'
    else:
        mode = 'wb'
    filename = os.path.expanduser(filename)

    with open(filename, mode) as fp:
        for x in data:
            fp.write((json.dumps(x) + "\n").encode('utf-8'))

UPPER_TO_LOWER = {
    'C++': 'cpp',
    'Java': 'java',
    'Python': 'python'
}

LOWER_TO_UPPER = {
    'cpp': 'C++',
    'java': 'Java',
    'python': 'Python'
}

FILE_SUFFIX = {
    'cpp': '.cpp',
    'python': '.py',
    'java': '.java'
}

class BaseProcessor():
    def __init__(self, language):
        self.parser = Parser(language)
    
    @staticmethod
    def get_text(src_lines, ast_node):
        if ast_node.start_point[0] == ast_node.end_point[0]:
            return src_lines[ast_node.start_point[0]][ast_node.start_point[1]:ast_node.end_point[1]]
        else:
            end_line = src_lines[ast_node.end_point[0]][:ast_node.end_point[1]]
            prev_lines = src_lines[ast_node.start_point[0]:ast_node.end_point[0]]
            return ''.join(prev_lines) + end_line
    
    @staticmethod
    def to_src_lines(codes):
        code_lines = codes.splitlines()
        return [c+'\n' for c in code_lines]


    def parse_ast(self, src_lines):
        def read_callable_point(byte_offset, point):
            row, column = point
            if row >= len(src_lines) or column >= len(src_lines[row]):
                return None
            return src_lines[row][column:].encode("utf8")
        
        tree = self.parser.parse(read_callable_point, encoding="utf8")
        return tree.root_node
    
    def get_function_name(self, root_node, src_lines):
        raise NotImplementedError
    
    def get_function_body(self, root_node, src_lines, function_name):
        raise NotImplementedError


class JavaProcessor(BaseProcessor):
    def __init__(self):        
        JAVA_LANGUAGE = Language(tsjava.language())
        super().__init__(JAVA_LANGUAGE)

    def get_function_body(self, root_node, src_lines, function_name):
        '''
            given function name and ast node, return function code.
        '''
        if root_node.type == 'method_declaration':
            function_name_node = root_node.child_by_field_name('name')
            extracted_func_name = BaseProcessor.get_text(src_lines, function_name_node)
            if extracted_func_name == function_name:
                return BaseProcessor.get_text(src_lines, root_node)
            
            return ""

        for child in root_node.children:
            result = self.get_function_body(child, src_lines, function_name)
            if result:
                return result
        return None
    
    def get_function_name(self, root_node, src_lines):
        if root_node.type == 'method_declaration':
            function_name_node = root_node.child_by_field_name('name')
            function_name = BaseProcessor.get_text(src_lines, function_name_node)
            return function_name
        
        else:
            for child in root_node.children:
                function_name = self.get_function_name(child, src_lines)
                if function_name != '':
                    return function_name
            
            return ''
       
    def get_class_name(self, root_node, src_lines):
        if root_node.type == 'class_declaration':
            class_name_node = root_node.child_by_field_name('name')
            class_name = BaseProcessor.get_text(src_lines, class_name_node)
            return class_name

        else:
            for child in root_node.children:
                class_name = self.get_class_name(child, src_lines)
                if class_name != '':
                    return class_name

            return ''
    
    def detokenize_code(self, code):
        
        NEWLINE_TOK = "NEW_LINE"
        # def detokenize_code(self, code: tp.Union[str, tp.List[str]]) -> str:

        # TODO make this cleaner with tree sitter AST ?
        assert isinstance(code, (list, str))
        if isinstance(code, list):
            code = " ".join(code)
        code = code.replace("ENDCOM", "\n")
        code = code.replace(NEWLINE_TOK, "\\n")
        code = code.replace("STRNEWLINE", "\\n")
        code = code.replace("▁", " ")
        fix_func_defines_pattern = re.compile(r"#define (.*) \(")
        detokenized = fix_func_defines_pattern.sub(r"#define \1(", code)
        return detokenized
    
    def format(self, code: str):
        temp_file = "./temp.java"
        with open(temp_file, "w") as f:
            f.write(code)
        
        try:
            cmd = f'clang-format {temp_file} --style="{{BasedOnStyle: Google, IndentWidth: 4}}"'
            proc = subprocess.run(
                cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, shell=True
            )
            formatted_code = proc.stdout.decode()
        except subprocess.CalledProcessError as e:
            print(f"clang-format failed with error code {e.returncode}")
            formatted_code = code
        finally:
            if os.path.exists(temp_file):
                shutil.rmtree(temp_file) if os.path.isdir(temp_file) else os.remove(temp_file)
        
        return formatted_code
    
    

class PythonProcessor(BaseProcessor):
    def __init__(self):        
        PYTHON_LANGUAGE = Language(tspython.language())
        super().__init__(PYTHON_LANGUAGE)

    def get_function_body(self, root_node, src_lines, function_name):
        if root_node is None or not src_lines:
            return ""

        if root_node.type == 'function_definition':
            function_name_node = root_node.child_by_field_name('name')
            if function_name_node is None:
                return ""

            extracted_func_name = BaseProcessor.get_text(src_lines, function_name_node)
            if extracted_func_name == function_name:
                return BaseProcessor.get_text(src_lines, root_node)

        for child in root_node.children:
            result = self.get_function_body(child, src_lines, function_name)
            if result:
                return result

        return ""
    
    def get_function_name(self, root_node, src_lines):
        if root_node.type == 'function_definition':
            function_name_node = root_node.child_by_field_name('name')
            function_name = BaseProcessor.get_text(src_lines, function_name_node)
            return function_name
        
        else:
            for child in root_node.children:
                function_name = self.get_function_name(child, src_lines)
                if function_name != '':
                    return function_name
            
            return ''

    def format(self, code: str):
        line_length = 88
        try:
            mode = black.FileMode(line_length=line_length)
            return black.format_str(code, mode=mode)
        except KeyboardInterrupt:
            raise
        except Exception:
            return code

    def detokenize_code(self, code):
        # replace recreate lines with \n and appropriate indent / dedent
        # removing indent/ dedent tokens
        NEWLINE_TOK = "NEW_LINE"
        assert isinstance(code, str) or isinstance(code, list)
        if isinstance(code, list):
            code = " ".join(code)
        code = code.replace("ENDCOM", NEWLINE_TOK)
        code = code.replace("▁", "SPACETOKEN")
        lines = code.split(NEWLINE_TOK)
        tabs = ""
        for i, line in enumerate(lines):
            line = line.strip()
            if line.startswith("INDENT "):
                tabs += "    "
                line = line.replace("INDENT ", tabs)
            elif line.startswith("DEDENT"):
                number_dedent = line.count("DEDENT")
                tabs = tabs[4 * number_dedent :]
                line = line.replace("DEDENT", "")
                line = line.strip()
                line = tabs + line
            elif line == "DEDENT":
                line = ""
            else:
                line = tabs + line
            lines[i] = line
        untok_s = "\n".join(lines)
        # find string and comment with parser and detokenize string correctly
        try:
            for toktype, tok, _, _, line in tokenize.tokenize(
                BytesIO(untok_s.encode("utf-8")).readline
            ):
                if toktype == tokenize.STRING or toktype == tokenize.COMMENT:
                    tok_ = (
                        tok.replace("STRNEWLINE", "\n")
                        .replace("TABSYMBOL", "\t")
                        .replace(" ", "")
                        .replace("SPACETOKEN", " ")
                    )
                    untok_s = untok_s.replace(tok, tok_)
        except KeyboardInterrupt:
            raise
        except:
            # TODO raise ValueError(f'Invalid python function \n {code}\n')
            pass
        # detokenize imports
        untok_s = (
            untok_s.replace(". ", ".")
            .replace(" .", ".")
            .replace("import.", "import .")
            .replace("from.", "from .")
        )
        # special strings
        string_modifiers = ["r", "u", "f", "rf", "fr", "b", "rb", "br"]
        for modifier in string_modifiers + [s.upper() for s in string_modifiers]:
            untok_s = untok_s.replace(f" {modifier} '", f" {modifier}'").replace(
                f' {modifier} "', f' {modifier}"'
            )
        untok_s = untok_s.replace("> >", ">>").replace("< <", "<<")
        return untok_s

class CppProcessor(BaseProcessor):
    def __init__(self):        
        CPP_LANGUAGE = Language(tscpp.language())
        super().__init__(CPP_LANGUAGE)

    def get_function_body(self, root_node, src_lines, function_name):
        '''
            given function name and ast node, return function code.
        '''
        if root_node.type == 'function_definition':
            func_name_node = root_node.child_by_field_name('declarator').child_by_field_name('declarator')
            if func_name_node and BaseProcessor.get_text(src_lines, func_name_node) == function_name:
                return BaseProcessor.get_text(src_lines, root_node)
        
        for child in root_node.children:
            result = self.get_function_body(child, src_lines, function_name)
            if result:
                return result
        return None

    def get_function_name(self, root_node, src_lines):
        if root_node.type == 'function_declarator':
            func_name_node = root_node.children[0]
            if func_name_node:
                return BaseProcessor.get_text(src_lines, func_name_node)

        else:
            for child in root_node.children:
                function_name = self.get_function_name(child, src_lines)
                if function_name != '':
                    return function_name

            return ''

    def detokenize_code(self, code):
        
        NEWLINE_TOK = "NEW_LINE"
        # def detokenize_code(self, code: tp.Union[str, tp.List[str]]) -> str:

        # TODO make this cleaner with tree sitter AST ?
        assert isinstance(code, (list, str))
        if isinstance(code, list):
            code = " ".join(code)
        code = code.replace("ENDCOM", "\n")
        code = code.replace(NEWLINE_TOK, "\n")
        code = code.replace("STRNEWLINE", "\\n")
        fix_func_defines_pattern = re.compile(r"#define (.*) \(")
        detokenized = fix_func_defines_pattern.sub(r"#define \1(", code)
        return detokenized
    
    def format(self, code: str):
        temp_file = "./temp.cpp"
        with open(temp_file, "w") as f:
            f.write(code)
        
        try:
            cmd = f'clang-format {temp_file} --style="{{BasedOnStyle: Google, IndentWidth: 4}}"'
            proc = subprocess.run(
                cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, shell=True
            )
            formatted_code = proc.stdout.decode()
        except subprocess.CalledProcessError as e:
            print(f"clang-format failed with error code {e.returncode}")
            formatted_code = code
        finally:
            if os.path.exists(temp_file):
                shutil.rmtree(temp_file) if os.path.isdir(temp_file) else os.remove(temp_file)
        
        return formatted_code
    
processors = {
    'java': JavaProcessor(),
    'python': PythonProcessor(),
    'cpp': CppProcessor()
}

# processors = None

IMPORT_HELPER = {
    "python": [
        "import math",
        "import re",
        "import sys",
        "import copy",
        "import datetime",
        "import itertools",
        "import collections",
        "import heapq",
        "import statistics",
        "import functools",
        "import hashlib",
        "import numpy",
        "import numpy as np",
        "import string",
        "from typing import *",
        "from collections import *",
    ],
    "cpp"   : [
        "#include<stdlib.h>",
        "#include<algorithm>",
        "#include<math.h>",
        "#include<stdio.h>",
        "#include<vector>",
        "#include<string>",
        "#include<climits>",
        "#include<cstring>",
        "#include<iostream>",
        "using namespace std;"
    ],
    "java": []
}

