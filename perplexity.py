import math
import logging

log = logging.getLogger("router.perplexity")

def calculate_perplexity(response_data: dict) -> float:
    """
    Calculate perplexity from the logprobs field of the API response,
    along with minimum token confidence, low-confidence token count, 
    and average top-k token entropy.
    Only logged for local LLM calls.
    """
    try:
        choices = response_data.get("choices", [])
        if not choices:
            log.warning("No choices found in response data for perplexity calculation.")
            return 0.0
            
        logprobs_info = choices[0].get("logprobs", None)
        if not logprobs_info:
            log.warning("No logprobs field found in choice. Make sure logprobs=true was requested.")
            return 0.0
            
        # Try new OpenAI format: logprobs.content is a list of dicts with "logprob"
        content = logprobs_info.get("content", [])
        if isinstance(content, list) and len(content) > 0:
            logprobs_list = []
            entropies = []
            
            for item in content:
                if isinstance(item, dict):
                    lp = item.get("logprob")
                    if lp is not None:
                        logprobs_list.append(float(lp))
                        
                    # Calculate entropy for this token's top_logprobs
                    top_lps_list = item.get("top_logprobs", [])
                    if isinstance(top_lps_list, list) and top_lps_list:
                        alt_logprobs = []
                        for alt in top_lps_list:
                            if isinstance(alt, dict):
                                alt_lp = alt.get("logprob")
                                if alt_lp is not None:
                                    alt_logprobs.append(float(alt_lp))
                        if alt_logprobs:
                            probs = [math.exp(a_lp) for a_lp in alt_logprobs]
                            sum_p = sum(probs)
                            if sum_p > 0:
                                norm_p = [p / sum_p for p in probs]
                                ent = -sum(p * math.log(p) for p in norm_p if p > 0)
                                entropies.append(ent)
                                
            if logprobs_list:
                # Perplexity
                avg = sum(logprobs_list) / len(logprobs_list)
                perp = math.exp(-avg)
                
                # Confidence List
                conf_list = [math.exp(lp) for lp in logprobs_list]
                min_conf = min(conf_list)
                
                # Low confidence token count (confidence < 50%)
                low_conf_count = sum(1 for c in conf_list if c < 0.5)
                
                # Entropy
                avg_entropy = sum(entropies) / len(entropies) if entropies else 0.0
                
                log.info("Calculated local LLM perplexity: %.4f (from %d tokens)", perp, len(logprobs_list))
                log.info("Minimum Token Confidence: %.6f (%.4f%%)", min_conf, min_conf * 100.0)
                log.info("Low-Confidence Token Count (prob < 50%%): %d out of %d tokens", low_conf_count, len(logprobs_list))
                log.info("Average Top-K Token Entropy: %.6f", avg_entropy)
                
                return perp
                
        # Try legacy/other format: logprobs.token_logprobs is a list of floats
        token_logprobs = logprobs_info.get("token_logprobs", [])
        if isinstance(token_logprobs, list) and len(token_logprobs) > 0:
            logprobs_list = [float(lp) for lp in token_logprobs if lp is not None]
            if logprobs_list:
                avg = sum(logprobs_list) / len(logprobs_list)
                perp = math.exp(-avg)
                
                conf_list = [math.exp(lp) for lp in logprobs_list]
                min_conf = min(conf_list)
                low_conf_count = sum(1 for c in conf_list if c < 0.5)
                
                log.info("Calculated local LLM perplexity (legacy format): %.4f (from %d tokens)", perp, len(logprobs_list))
                log.info("Minimum Token Confidence (legacy format): %.6f (%.4f%%)", min_conf, min_conf * 100.0)
                log.info("Low-Confidence Token Count (prob < 50%%, legacy format): %d out of %d tokens", low_conf_count, len(logprobs_list))
                
                return perp

        log.warning("Could not parse logprobs structure in response: %s", logprobs_info)
        return 0.0
    except Exception as e:
        log.error("Exception during perplexity calculation: %s", e)
        return 0.0
