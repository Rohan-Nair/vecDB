package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// consts
const OLLAMA_URL = "http://localhost:11434/api/embed"
const MODEL_ID = "qwen3-embedding:0.6b"

// -- end

// types
type chunk struct {
	Text  string  `json:"text"`
	Score float64 `json:"score"`
}

type searchResult struct {
	Chunks []chunk `json:"chunks"`
}

type record struct {
	Id          uuid.UUID `json:"id"`
	Vector      []float64 `json:"vector"`
	Text        string    `json:"text"`
	ChunkNumber int       `json:"chunkId"`
}

type job struct {
	Text        string
	ChunkNumber int
}

type ollama_request struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

type ollama_response struct {
	Model      string      `json:"string"`
	Embeddings [][]float64 `json:"embeddings"`
}

// -- end

func main() {
	var command string
	fmt.Print("which operation? -> ")
	reader := bufio.NewReader(os.Stdin)
	command, _ = reader.ReadString('\n')
	command = strings.TrimSpace(command)

	switch command {
	case "insert":
		var input string
		fmt.Print("input -> ")
		input, _ = reader.ReadString('\n')
		input = strings.TrimSpace(input)

		var batching int
		fmt.Print("press 0 for fixed and 1 for paragraph batching: ")
		fmt.Fscan(reader, &batching)
		if batching != 0 && batching != 1 {
			fmt.Print("nope")
			return
		}
		insert(&input, batching)
	case "search":
		var query string
		fmt.Print("search ->")
		query, _ = reader.ReadString('\n')
		query = strings.TrimSpace(query)
		var topK int
		fmt.Print("topK ->")
		fmt.Fscan(reader, &topK)
		searchResults := search(&query, topK)
		jsonResults, err := json.MarshalIndent(searchResults, "", "  ")
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println("search results", string(jsonResults))
	default:
		fmt.Println("No such command")
	}
}

func insert(ip *string, fixed int) {
	switch fixed {
	case 0:
		var batchSize int
		fmt.Print("batch size (max number of characters in each batch) -> ")
		fmt.Scan(&batchSize)
		charLen := len(*ip)
		batchCount := (charLen + batchSize - 1) / batchSize

		fmt.Println("inserting", batchCount, "batches using fixed batching, for ", charLen, "characters")
		createFixedBatching(ip, batchCount, charLen, batchSize)

	case 1:
		fmt.Println("paragraph batching")
	default:
		fmt.Println("No batching mentioned")
	}
}

func search(q *string, topK int) searchResult {
	fmt.Println("searching")
	var results searchResult
	// searching using the query string q and cosine similarity with the records in the database
	client := &http.Client{Timeout: time.Second * 30}
	embedding, err := getEmbeddingNew((*q), client)
	if err != nil {
		log.Fatal("Could not process the query")
	}
	chunks := cosineSimilaritySearch(embedding, topK)
	results.Chunks = chunks
	return results
}

// utils
func getEmbeddingNew(j string, client *http.Client) (embedding []float64, err error) {
	ollamareq := &ollama_request{
		Model: MODEL_ID,
		Input: []string{j},
	}
	body, err := json.Marshal(ollamareq)
	if err != nil {
		log.Println("Unable to marshal the json while creating the ollama req")
		return
	}
	req, err := http.NewRequest(http.MethodPost, OLLAMA_URL, bytes.NewReader(body))
	if err != nil {
		return
	}
	resp, err := client.Do(req)
	if err != nil {
		log.Println("Model failed to embed the text")
		return
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		log.Println("Model failed to embed the text, status code: ", resp.StatusCode, "response body: ", string(body))
		return
	}
	var ollamaResponse ollama_response
	err = json.NewDecoder(resp.Body).Decode(&ollamaResponse)
	resp.Body.Close()
	if err != nil {
		return
	}
	if len(ollamaResponse.Embeddings) == 0 {
		log.Println("No embedding returned")
		return nil, errors.New("No embedding returned")
	}
	return ollamaResponse.Embeddings[0], nil
}

func cosineSimilaritySearch(embedding []float64, topK int) []chunk {
	var results []chunk
	file, err := os.Open("records.json")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()

	var records []record

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		var rec record
		err := json.Unmarshal(scanner.Bytes(), &rec)
		if err != nil {
			log.Fatal(err)
		}
		records = append(records, rec)
	}

	if err := scanner.Err(); err != nil {
		log.Fatal(err)
	}

	// print the number of records in the database
	fmt.Println("Number of records in the database:", len(records))

	// calculate the cosine similarity between the embedding and each record's vector
	for _, rec := range records {
		var score float64

		var dot float64
		var magQuery float64
		var magRecord float64

		for i := 0; i < len(embedding); i++ {
			dot += embedding[i] * rec.Vector[i]
			magQuery += embedding[i] * embedding[i]
			magRecord += rec.Vector[i] * rec.Vector[i]
		}

		score = dot / (math.Sqrt(magQuery) * math.Sqrt(magRecord))

		recScore := chunk{
			Text:  rec.Text,
			Score: score,
		}
		results = append(results, recScore)
	}

	// sort the results by score in descending order
	sort.Slice(results, func(i, j int) bool {
		return results[i].Score > results[j].Score
	})

	// return the topK results
	if len(results) > topK {
		return results[:topK]
	}
	return results
}

func worker(jobs <-chan job, results chan<- record, client *http.Client, workerWG *sync.WaitGroup) {
	defer workerWG.Done()
	for j := range jobs {
		id := uuid.New()
		embedding, err := getEmbeddingNew(j.Text, client)
		if err != nil {
			log.Println("error was thrown: ", err)
			continue
		}

		results <- record{
			Id:          id,
			Vector:      embedding,
			Text:        j.Text,
			ChunkNumber: j.ChunkNumber,
		}
	}
}

func writer(results <-chan record, file *os.File, writerWG *sync.WaitGroup) {
	defer writerWG.Done()
	for currRecord := range results {
		data, err := json.Marshal(currRecord)
		if err != nil {
			log.Println(err)
			return
		}
		data = append(data, '\n')

		if _, err := file.Write(data); err != nil {
			log.Println(err)
			return
		}
	}
}

func createFixedBatching(ip *string, batchCount int, length int, batchSize int) {
	if batchSize <= 0 {
		fmt.Println("batch size must be greater than 0")
		log.Fatal("batch size must be greater than 0")
	}
	var text string
	var texts []string
	file, err := os.OpenFile("records.json", os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()

	for i := 0; i < length; i += batchSize {
		end := min(i+batchSize, length)
		text = (*ip)[i:end]
		texts = append(texts, text)
	}
	client := &http.Client{Timeout: time.Second * 30}
	const numWorkers = 5
	jobs := make(chan job, numWorkers)
	results := make(chan record, numWorkers)

	// starding the workers
	var workerWG sync.WaitGroup
	for w := 1; w <= numWorkers; w++ {
		workerWG.Add(1)
		go worker(jobs, results, client, &workerWG)
	}

	// starting the writer worker
	var writerWg sync.WaitGroup
	writerWg.Add(1)
	go writer(results, file, &writerWg)

	for i, text := range texts {
		j := job{Text: text, ChunkNumber: i + 1}
		jobs <- j
	}
	close(jobs)
	workerWG.Wait()
	close(results)
	writerWg.Wait()

	fmt.Println("Uploaded", batchCount, " number of batches")
}

// -- end

// graveyard
func worker_old(text string, i int, batchSize int, file *os.File) {
	// worker function to create the embedding
	id := uuid.New()
	req := &ollama_request{
		Model: MODEL_ID,
		Input: []string{text},
	}
	body, err := json.Marshal(req)
	if err != nil {
		return
	}

	resp, err := http.Post(OLLAMA_URL, "application/json", bytes.NewBuffer(body))
	if err != nil {
		fmt.Println("Model failed to embed the text")
		return
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		log.Fatal("Model failed to embed the text, status code: ", resp.StatusCode, "response body: ", string(body))
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		log.Fatal(err)
	}
	resp.Body.Close()

	var ollamaResponse ollama_response
	err = json.Unmarshal(data, &ollamaResponse)
	if err != nil {
		log.Fatal(err)
	}

	embedding := ollamaResponse.Embeddings[0]

	currRecord := &record{
		Id:          id,
		Vector:      embedding,
		Text:        text,
		ChunkNumber: (i / batchSize) + 1,
	}
	currRecordJson, err := json.Marshal(currRecord)
	if err != nil {
		log.Fatal(err)
	}

	if _, err := file.Write(currRecordJson); err != nil {
		log.Fatal(err)
	}
	if _, err := file.WriteString("\n"); err != nil {
		log.Fatal(err)
	}
}

func getEmbedding(q *string) []float64 {
	req := &ollama_request{
		Model: MODEL_ID,
		Input: []string{*q},
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil
	}

	resp, err := http.Post(OLLAMA_URL, "application/json", bytes.NewBuffer(body))
	if err != nil {
		fmt.Println("Model failed to embed the text")
		return nil
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)

	var ollamaResponse ollama_response
	err = json.Unmarshal(data, &ollamaResponse)
	if err != nil {
		log.Fatal(err)
	}
	return ollamaResponse.Embeddings[0]
}
