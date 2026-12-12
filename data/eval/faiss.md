# FAISS notes

FAISS is a library for similarity search and clustering of dense vectors, developed at Meta. IndexFlatL2 performs exact brute-force search using Euclidean distance. IndexFlatIP performs exact search using the inner product, and on L2-normalised vectors the inner product equals cosine similarity.

IndexIDMap wraps another index so that vectors can be added with custom 64-bit integer IDs. The add_with_ids method stores each vector together with its ID. The remove_ids method deletes vectors by ID from an ID-mapped flat index.

A search call returns two arrays, the distances and the labels. When fewer than k vectors exist the missing labels are set to -1. An IDSelector restricts a search to a subset of IDs, and IDSelectorBatch takes an explicit list of IDs.

Flat indexes need no training and their search cost grows linearly with the number of vectors. A float32 flat index uses 4 bytes per dimension for every vector, so 100000 vectors of 768 dimensions need about 307 MB. IndexIVFFlat splits the vectors into nlist clusters and visits only nprobe of them at query time. IVF and product quantization indexes must be trained on representative data before vectors are added.

Product quantization compresses each vector into a short code to save memory. IndexHNSWFlat builds a layered graph for approximate search, and its parameter M sets the number of neighbours per node. The functions write_index and read_index save an index to disk and load it back. The faiss-cpu package contains the CPU build, and a separate faiss-gpu package targets GPUs.
