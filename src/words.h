// Word suggestions for the on-screen keyboard. Plain C, also built on the host by tools/typing_cost.py.
#pragma once
#include "model.h"
#define SUG_LEN 24
#define NSUG 2
extern const char word_text[];
extern const u16 word_off[], word_letter[27], next_start[], next_id[];
// Fill out[] with up to NSUG words that could finish, or follow, the text typed so far. recent[0..nrecent) are words
// from the conversation, newest first. Returns the count; *typed is how many letters of the word are already there.
int suggest(const char *in, int len, char (*recent)[SUG_LEN], int nrecent, char out[NSUG][SUG_LEN], int *typed);
int word_common(const char *w); // among the 60 most used words with its first letter
