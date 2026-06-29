Minimal implementation of a local vector db in Golang. 

Insert and query vectors with cosine similarity.

Insert: stores vectors to a jsonl file. 
Search: queries vectors with cosine similarity and takes in topK parameter to return the top K most similar vectors.

Pending:
- check milvus, ann, hnsw
- goroutines to embed (consider load on ollama) 
- duplicate code
- sliding window / paragraph batching 
