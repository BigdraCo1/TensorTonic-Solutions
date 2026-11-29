import numpy as np

def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    bank_ids = (byte_addresses // bank_width_bytes) % num_banks
    un_bank_ids = np.unique(bank_ids)
    conflict_degree = np.empty(bank_ids.size, dtype=np.int64)
    for val in un_bank_ids:
        mask = (bank_ids == val)
        masked_byte_addresses = np.unique(byte_addresses[mask])
        conflict_deg = masked_byte_addresses.size
        conflict_degree[mask] = conflict_deg
    
    return dict(bank_ids=bank_ids, conflict_degree=conflict_degree)
    
