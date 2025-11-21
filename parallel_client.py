from parallel import Parallel

client = Parallel(api_key="")
response = client.beta.search(mode="one-shot", max_results=10,
                                  objective="Find information about quadratic equations from https://tutorial.math.lamar.edu/classes/alg/solvequadraticeqnsi.aspx")
print("".join("".join(excerpt for excerpt in value.excerpts) for value in response.results))