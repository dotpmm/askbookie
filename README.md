# AskBookie

I got into RAG because of a hackathon in my first semester, where my team and I built a Q&A tool from [PES University's subreddit](https://www.reddit.com/r/PESU/) and took [first place](https://lnkd.in/p/dUyAm__e). After the hackathon, I wanted to go deeper into RAG and try things like multi-query retrieval, rank fusion, and reranking, which attracted me. So, I decided to make a RAG on my university course material.

And thats how AskBookie was born. I experimented with chunking and settled on the current slide plus half of each neighboring slide stratergy, which gave me the best results in my test runs. I then indexed the slides in Qdrant, used Gemini to answer questions with slide references, and worked with [Thanas](https://github.com/Thanas-R) on the web frontend

Thanks to Thanas for making a really beautiful frontend, [Take a look at the original frontend.](https://ask-bookie.vercel.app/)

We kept hitting Gemini's free quota, and when Qdrant changed its plans and started asking for a credit card, we couldn't afford to keep the service running. So we took it down, and it's no more functional.

## What it is now?

AskBookie is now a command-line tool for asking questions about your own documents. It indexes one chunk per page in Qdrant Cloud or on a local Qdrant server configured with an API key.

For each question, it searches several rewrites, combines the results with reciprocal rank fusion, and reranks the pages before answering with page citations. To keep it close to its roots, it still uses a single Gemini API key for everything from embeddings to reranking and answering!

## Wanna run it?

Clone the repo, copy `.env.example` to `.env`, and fill in your Gemini and Qdrant credentials.

```sh
uv sync --locked
uv run python src/main.py index notes.pdf
uv run python src/main.py ask DOCUMENT_ID "What are the main conclusions?"
```

Replace `DOCUMENT_ID` with the `document_id` printed by `index`.

PDF, UTF-8 text, and Markdown work directly. Office files need LibreOffice. Scanned PDFs need OCR first. You can edit the [answer prompt](src/answer_prompt.txt) as long as you keep the `${context}` and `${question}` placeholders intact.

## Where I'm leaving it

I learned a lot about deployment, running a service, and how RAG works under the hood. There's plenty I'd improve, but I'd rather spend that time on something new, so I'm no longer maintaining it.

I wouldn't use it for serious document Q&A. It's a fun project I built as a student to learn how all of this fits together!
