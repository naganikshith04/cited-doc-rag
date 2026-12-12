# SQLite FTS5 notes

FTS5 is a virtual table module for SQLite that provides full-text search. A table is created with CREATE VIRTUAL TABLE followed by USING fts5 and a list of column names. The MATCH operator runs a full-text query against the table.

The bm25() auxiliary function returns a relevance score for each matching row. Lower values mean better matches because bm25() returns negative numbers. The ranking function uses fixed parameters of k1 equal to 1.2 and b equal to 0.75.

The default tokenizer is unicode61. The porter tokenizer wraps another tokenizer and applies the Porter stemming algorithm. Stemming lets a query for running match a document that contains runs.

An external content table keeps the text in an ordinary table and stores only the index inside FTS5. Triggers on INSERT, UPDATE and DELETE keep the index in sync with the ordinary table. The rebuild command recreates the whole index from the content table. The optimize command merges all index segments into one.

Boolean operators must be written in uppercase, for example AND, OR and NOT. The NEAR operator finds terms that occur within a given number of tokens of each other. A trailing asterisk makes a prefix query, so emb* matches embedding. A phrase is written inside double quotes.

The highlight() function returns the full text with matches wrapped in markers. The snippet() function returns only a short fragment around the matches. The detail option can be full, column or none, and a lower setting makes the index smaller.
