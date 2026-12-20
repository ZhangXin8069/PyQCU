import argparse
import re
def IntList(str):
    try:
        # Split the input string into a list of integers
        # int_list = list(map(int, str.split()))
        int_list = list(map(int, re.split(r'[ ,]+', str)))
        return int_list
    except ValueError:
        # Raise an error if unable to convert to integers
        # raise argparse.ArgumentTypeError("IntList must be a space-separated list of integers")
        raise argparse.ArgumentTypeError("IntList must be a space-separated or comma-separated list of integers")

def FloatList(str):
    try:
        # Split the input string into a list of integers
        # int_list = list(map(int, str.split()))
        int_list = list(map(float, re.split(r'[ ,]+', str)))
        return int_list
    except ValueError:
        # Raise an error if unable to convert to integers
        # raise argparse.ArgumentTypeError("IntList must be a space-separated list of integers")
        raise argparse.ArgumentTypeError("FloatList must be a space-separated or comma-separated list of float")

# def StrList(str):
#     try:
#         int_list = list(map(str, re.split(r'[ ,]+', str)))
#         return int_list
#     except ValueError:
#         raise argparse.ArgumentTypeError("StrList must be a space-separated or comma-separated list of str")

# import re

def StrList(s):
    """
    Convert a comma- or space-separated string into a list of strings
    For example: "a,b,c" -> ["a", "b", "c"]
                 "a b c" -> ["a", "b", "c"]
    """
    if not s:
        return []

    # Split using regex, supporting commas, spaces, or mixed delimiters
    result = re.split(r'[ ,]+', s.strip())

    # Filter out empty strings
    return [item for item in result if item]


