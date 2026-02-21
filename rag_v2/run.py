#!/usr/bin/env python
"""
FinRAG v2 — Main CLI

Commands:
    python run.py ingest              # index all content folders (incremental)
    python run.py ingest --force      # re-index from scratch
    python run.py add <url_or_path>   # add one URL or file immediately
    python run.py query "..."         # hybrid retrieve + rerank
    python run.py stats               # show index statistics
    python run.py enrich-status       # show enrichment progress across corpus
    python run.py enrich-scan         # queue next batch of chunks for Claude to enrich
    python run.py enrich-scan --type docs   # queue doc summaries instead
    python run.py enrich-scan --batch 20    # custom batch size
    python run.py enrich-write        # apply Claude's enrichments to LanceDB
    python run.py                     # interactive mode

Examples:
    python run.py add "https://arxiv.org/abs/2301.07686"
    python run.py add "https://reddit.com/r/algotrading/comments/xyz/..."
    python run.py add "https://notion.so/myworkspace/Notes-abc123"
    python run.py add "/path/to/new-book.pdf"
    python run.py query "momentum factor with volatility targeting"
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def show_stats():
    import lancedb
    from config import LANCE_DIR, TABLE_NAME, BM25_PATH

    db = lancedb.connect(str(LANCE_DIR))
    if TABLE_NAME not in db.table_names():
        print("No index found. Run: python run.py ingest")
        return

    tbl = db.open_table(TABLE_NAME)
    df  = tbl.to_pandas()

    print("\n" + "=" * 60)
    print("  FinRAG v2 -- Index Statistics")
    print("=" * 60)
    print(f"  Total chunks:    {len(df):,}")
    print(f"  Embedding dim:   {len(df.iloc[0]['vector'])}")
    print(f"  BM25 index:      {'YES' if BM25_PATH.exists() else 'NO'}")
    print(f"  LanceDB path:    {LANCE_DIR}")
    print()

    # Content-type breakdown (new column added by schema migration)
    if "content_type" in df.columns:
        print("  By content type:")
        for ctype, group in df.groupby("content_type"):
            sources = group["source"].nunique()
            print(f"    {ctype:10s}: {len(group):,} chunks | {sources} source(s)")
        print()

    # Per-source breakdown
    print("  Per-source breakdown:")
    for source, group in df.groupby("source"):
        sections  = group["page"].nunique()
        chunks    = len(group)
        avg_words = group["word_count"].mean()
        ctype     = group["content_type"].iloc[0] if "content_type" in df.columns else "pdf"

        # Truncate long source names (URLs)
        display = source if len(source) <= 55 else source[:52] + "..."
        print(f"    [{ctype}] {display}")
        print(f"      sections: {sections} | chunks: {chunks} | avg words: {avg_words:.0f}")

    print("=" * 60)


def main():
    args = sys.argv[1:]

    # ── Interactive mode ─────────────────────────────────────────────────
    if not args:
        print("\n" + "=" * 60)
        print("  FinRAG v2 -- God-Tier Quant Research Brain")
        print("  BGE-M3 + BM25 Hybrid | BGE-Reranker | LanceDB")
        print("=" * 60)
        print("  Commands: ingest | add <url/path> | query <q> | stats | quit")
        print("=" * 60)

        while True:
            try:
                cmd = input("\n> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nBye.")
                break
            if not cmd:
                continue
            if cmd.lower() in ("quit", "exit", "q"):
                break
            elif cmd.lower().startswith("ingest"):
                force = "--force" in cmd
                from ingest import ingest_all
                ingest_all(force=force)
            elif cmd.lower().startswith("add "):
                target = cmd[4:].strip()
                from ingest import ingest_single
                count = ingest_single(target)
                if count:
                    print(f"  Added {count:,} new chunks.")
                else:
                    print("  No new content added (already indexed or error).")
            elif cmd.lower() == "stats":
                show_stats()
            else:
                from retrieve import hybrid_retrieve, print_results
                results = hybrid_retrieve(cmd)
                print_results(cmd, results)

        return

    # ── ingest ───────────────────────────────────────────────────────────
    if args[0] == "ingest":
        force = "--force" in args
        from ingest import ingest_all
        ingest_all(force=force)

    # ── add ──────────────────────────────────────────────────────────────
    elif args[0] == "add":
        if len(args) < 2:
            print("Usage: python run.py add <url_or_filepath>")
            print()
            print("Examples:")
            print("  python run.py add \"https://arxiv.org/abs/2301.07686\"")
            print("  python run.py add \"https://reddit.com/r/algotrading/comments/...\"")
            print("  python run.py add \"/path/to/new-paper.pdf\"")
            print("  python run.py add \"FinNotion/My Strategy Notes.md\"")
            sys.exit(1)

        # Join remaining args in case path/URL has spaces
        target = " ".join(args[1:]).strip()

        print(f"\n  Adding: {target}")
        from ingest import ingest_single
        count = ingest_single(target)

        if count > 0:
            print(f"\n  Successfully added {count:,} new chunks.")
            print("  BM25 index rebuilt. Ready to query.")
        else:
            print("\n  No new content added (already indexed or could not extract content).")

    # ── stats ────────────────────────────────────────────────────────────
    elif args[0] == "stats":
        show_stats()

    # ── enrich-status ────────────────────────────────────────────────────
    elif args[0] == "enrich-status":
        from enrich import enrich_status
        enrich_status()

    # ── enrich-scan ──────────────────────────────────────────────────────
    elif args[0] == "enrich-scan":
        scan_type = "chunks"
        if "--type" in args:
            idx = args.index("--type")
            if idx + 1 < len(args):
                scan_type = args[idx + 1]

        batch_size = None
        if "--batch" in args:
            idx = args.index("--batch")
            if idx + 1 < len(args):
                try:
                    batch_size = int(args[idx + 1])
                except ValueError:
                    print(f"  [ERROR] --batch requires an integer, got: {args[idx + 1]}")
                    sys.exit(1)

        from enrich import scan_chunks, scan_docs
        if scan_type == "docs":
            scan_docs(batch_size=batch_size or 5)
        else:
            scan_chunks(batch_size=batch_size or 15)

    # ── enrich-write ─────────────────────────────────────────────────────
    elif args[0] == "enrich-write":
        from enrich import write_enrichments
        write_enrichments()

    # ── query ────────────────────────────────────────────────────────────
    elif args[0] == "query":
        question = " ".join(args[1:]).strip()
        if not question:
            question = input("Query: ").strip()
        from retrieve import hybrid_retrieve, print_results
        results = hybrid_retrieve(question)
        print_results(question, results)

    # ── bare query (no subcommand) ────────────────────────────────────────
    else:
        question = " ".join(args).strip()
        from retrieve import hybrid_retrieve, print_results
        results = hybrid_retrieve(question)
        print_results(question, results)


if __name__ == "__main__":
    main()
