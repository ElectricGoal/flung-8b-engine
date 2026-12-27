"""B's eval/recall.py on prompts nobody tuned on: trial t asks prompt t + OFFSET. usage: recall_new.py OFFSET (recall.py arguments)"""
import sys
sys.path.insert(0, "/home/toxu/Workspace/soloq/b/eval")
import recall
off, f = int(sys.argv.pop(1)), recall.needle_prompt
recall.needle_prompt = lambda pool, size, place, trial, count: f(pool, size, place, trial + off, count)
recall.main()
