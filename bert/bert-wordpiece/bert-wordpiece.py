def wordpiece_tokenize(text: str, vocab: dict,
                       unk_token: str = "[UNK]", max_word_length: int = 100) -> list:
    """
    Returns the WordPiece tokens as a list of strings.
    """
    lowercase_text = text.lower()
    w = lowercase_text.split()
    current_str = ""
    curr_word_idx = 0
    res = []
    tmp = []
    check_pf = True
    check_continuation = False
    prefix = []
    continuation = []
    for k in vocab:
      if k.startswith("##"):
          continuation.append(k[2:])
      elif (k != unk_token):
          prefix.append(k)
    while curr_word_idx < len(w):
        word = w[curr_word_idx]
        l = len(word)
        if l > max_word_length:
            res.append(unk_token)
            tmp = []
            check_pf = True
            check_continuation = False
            curr_word_idx += 1
            if curr_word_idx == len(w):
                break
            word = w[curr_word_idx]
            l = len(word)
        if check_pf:
            matches = {pf: len(pf) for pf in prefix if word.startswith(pf)}
            best_prefix, length = max(matches.items(), key=lambda item: item[1], default=(None, 0))
            if best_prefix is None:
                res.append(unk_token)
                tmp = []
                check_pf = True
                check_continuation = False
                curr_word_idx += 1
            else:
                current_str += best_prefix
                tmp.append(best_prefix)
                check_pf = False
                check_continuation = True
                if (l == len(current_str)):
                    current_str = ""
                    res.extend(tmp)
                    tmp = []
                    check_pf = True
                    check_continuation = False
                    curr_word_idx += 1
        if check_continuation:
            matches = {ct: len(ct) for ct in continuation if word.startswith(current_str + ct)}
            best_ct, length = max(matches.items(), key=lambda item: item[1], default=(None, 0))
            if best_ct is None:
                res.append(unk_token)
                tmp = []
                check_pf = True
                check_continuation = False
                curr_word_idx += 1
            else:
                current_str += best_ct
                tmp.append("##" + best_ct)
            if (l == len(current_str)):
                current_str = ""
                res.extend(tmp)
                tmp = []
                check_pf = True
                check_continuation = False
                curr_word_idx += 1
    return res
            
        
        
        
                

        
        
                
        
        
        