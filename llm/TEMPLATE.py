TEMPLATE = """
You are an expert in table interpretation and reasoning on the schema.org schema.
What is the header of the column {column_index} in the table below {table}?
The column data are also provided here {col_data}.
The possible answers are: {possible_answers}. 
The Domain of the table is {domain}.
Each time choose the most specific anwers that fits ALL the values in the column, not just some of them.
After careful consideration, please provide only the word of the correct header. The answer should be one of the possible answers.
"""
# TEMPLATE = """
# You are an expert in table interpretation and reasoning on the schema.org schema.
# What is the header of the column {column_index} in the table below {table}?
# The column data are also provided here {col_data}.
# The possible answers are: {possible_answers}. 
# The Domain of the table is {domain}.
# Choose the most specific answer that fits ALL the values in the column, not just some of them.   # new
# Do not use "address" for a place or organisation name, and do not use a generic label like "Organisation" or "Place" when a more specific one is in the list (e.g. Company, Locality).   # new
# If you are not sure, please answer "nope".
# After careful consideration, please provide only the word of the correct header, with no punctuation or explanation. The answer should be one of the possible answers.   # changed
# """