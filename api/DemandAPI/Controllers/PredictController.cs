using Microsoft.AspNetCore.Mvc;
using System.Text;
using System.Text.Json;

namespace DemandAPI.Controllers;

[ApiController]
[Route("api/[controller]")]
public class PredictController : ControllerBase
{
    private readonly IHttpClientFactory _httpClientFactory;

    public PredictController(IHttpClientFactory httpClientFactory)
    {
        _httpClientFactory = httpClientFactory;
    }

    [HttpGet]
    public async Task<IActionResult> Get(
        [FromQuery] string storeId,
        [FromQuery] string itemId,
        [FromQuery] double price,
        [FromQuery] int promo,
        [FromQuery] string? date = null)
    {
        var client = _httpClientFactory.CreateClient("ML");

        var payload = new
        {
            store_id = storeId,
            item_id = itemId,
            price,
            promo,
            date = date,
        };

        var json = JsonSerializer.Serialize(payload);
        var content = new StringContent(json, Encoding.UTF8, "application/json");

        var response = await client.PostAsync("/predict", content);

        if (!response.IsSuccessStatusCode)
        {
            var error = await response.Content.ReadAsStringAsync();
            return StatusCode((int)response.StatusCode, error);
        }

        var result = await response.Content.ReadAsStringAsync();
        return Content(result, "application/json");
    }
}
