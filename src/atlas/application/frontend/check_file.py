with open('src/atlas/application/frontend/src/components/market/market.test.tsx', 'r') as f:
    content = f.read()
print('Has vi.mock:', 'vi.mock' in content)
print('Has import * as api:', 'import * as api' in content)
print('Has from atlas:', 'from atlas' in content)
