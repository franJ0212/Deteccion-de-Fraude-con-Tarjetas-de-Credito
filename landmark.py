import numpy as np
from random import choice

def select_m_representative_points(Dissim:np.ndarray, m:int):
    """
    Select m representative points based on distances.

    Parameters:
    - Dissim (np.ndarray): Square symmetric matrix of pairwise distances.
    - m (int): Number of points to select.

    Returns:
    - selected_points (list): List of indices of the selected points.
    """
    n = Dissim.shape[0]
    if m > n:
        raise ValueError("m cannot be greater than the number of points (n).")
    
    # Initialization
    selected_points = []
    remaining_points = set(range(n))
    min_distances = np.full(n, np.inf)  # Track minimum distances to selected points

    # Step 1: Select one observation at random
    i = choice(list(remaining_points))
    selected_points.append(i)
    remaining_points.remove(i)

    # Update distances for all remaining points
    min_distances = np.minimum(min_distances, Dissim[i])

    # Main loop until we store m points
    while len(selected_points) < m:
        # Step 3: Select point j' with maximum min_distances
        j_prime = np.argmax(min_distances[list(remaining_points)])
        j_prime = list(remaining_points)[j_prime]

        selected_points.append(j_prime)
        remaining_points.remove(j_prime)
        if len(selected_points) >= m:
            break

        # Update distances using the newly added point
        min_distances = np.minimum(min_distances, Dissim[j_prime])

        # Step 5: Find i where d_{ji} is closest to the median of current distances
        remaining_distances = min_distances[list(remaining_points)]
        median_distance = np.median(remaining_distances)

        # Find the point whose distance is closest to the median
        i = list(remaining_points)[np.argmin(np.abs(remaining_distances - median_distance))]

        selected_points.append(i)
        remaining_points.remove(i)

        # Update distances using the newly added point
        min_distances = np.minimum(min_distances, Dissim[i])

    return selected_points