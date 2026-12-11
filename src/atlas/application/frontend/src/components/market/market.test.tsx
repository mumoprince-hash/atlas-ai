// M4.6 Market Observer frontend tests
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { api } from '../../services/api'
import { wsService } from '../../services/websocket'

// Mock fetch for API tests
const mockFetch = vi.fn()
vi.stubGlobal('fetch', mockFetch)

describe('API Service', () => {
  beforeEach(() => {
    mockFetch.mockReset()
  })

  it('listInstruments calls GET /market/instruments', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ instruments: [], provider: 'coinbase', total: 0 }))
    )
    await api.listInstruments()
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/instruments'),
      expect.objectContaining({ headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('getMarketOverview calls GET /market/overview', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ overview: { instrument_id: 'BTC/USD' } }))
    )
    await api.getMarketOverview('BTC/USD')
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/overview?instrument_id='),
      expect.objectContaining({ headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('getMarketCandles calls GET /market/candles', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ instrument_id: 'BTC/USD', candles: [], total: 0 }))
    )
    await api.getMarketCandles('BTC/USD', '1h')
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/candles?instrument_id='),
      expect.objectContaining({ headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('getMarketWatchlist calls GET /market/watchlist', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ watchlist: [], total: 0 }))
    )
    await api.getMarketWatchlist()
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/watchlist'),
      expect.objectContaining({ headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('addToWatchlist calls POST /market/watchlist', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ watchlist: [], total: 1 }))
    )
    await api.addToWatchlist({
      instrument_id: 'BTC/USD',
      symbol: 'BTC/USD',
      asset_class: 'crypto',
      added_at: '2024-01-01T10:00:00Z',
    })
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/watchlist'),
      expect.objectContaining({ method: 'POST', headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('removeFromWatchlist calls DELETE /market/watchlist/:id', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ watchlist: [], total: 0 }))
    )
    await api.removeFromWatchlist('BTC/USD')
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/market/watchlist/BTC%2FUSD'),
      expect.objectContaining({ method: 'DELETE', headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })

  it('getDataQuality calls GET /data-quality-summary', async () => {
    mockFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ overall_status: 'HEALTHY' }))
    )
    await api.getDataQuality('BTC/USD', '1h')
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/data-quality-summary'),
      expect.objectContaining({ headers: expect.objectContaining({ 'Content-Type': 'application/json' }) })
    )
  })
})

describe('WebSocketService', () => {
  it('has connectMarket method', () => {
    expect(typeof wsService.connectMarket).toBe('function')
  })

  it('has disconnectMarket method', () => {
    expect(typeof wsService.disconnectMarket).toBe('function')
  })

  it('has subscribeMarket method', () => {
    expect(typeof wsService.subscribeMarket).toBe('function')
  })

  it('has unsubscribeMarket method', () => {
    expect(typeof wsService.unsubscribeMarket).toBe('function')
  })

  it('has isMarketConnected method', () => {
    expect(typeof wsService.isMarketConnected).toBe('function')
  })

  it('has onMarketMessage method', () => {
    expect(typeof wsService.onMarketMessage).toBe('function')
  })

  it('has getMarketSubscriptions method', () => {
    expect(typeof wsService.getMarketSubscriptions).toBe('function')
  })

  it('getMarketSubscriptions returns empty array initially', () => {
    expect(wsService.getMarketSubscriptions()).toEqual([])
  })
})
