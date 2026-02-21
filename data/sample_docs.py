"""
Corpus de exemplo para demos de RAG Engineering.
Documentos realistas: API docs, wiki interna, troubleshooting guides.
"""

# ── Documentação de API ──────────────────────────────────────────────────────

API_DOCS = [
    {
        "id": "api-auth-01",
        "title": "Autenticação - API Gateway",
        "source": "api-docs",
        "category": "authentication",
        "updated_at": "2024-11-15",
        "content": """# Autenticação na API Gateway

A API Gateway utiliza OAuth 2.0 com tokens JWT para autenticação. Todos os endpoints
requerem um Bearer token válido no header Authorization.

## Fluxo de Autenticação

1. O cliente faz POST para `/auth/token` com client_id e client_secret
2. O servidor valida as credenciais e retorna um access_token (válido por 1h) e refresh_token (válido por 30 dias)
3. O cliente inclui o access_token em todas as requisições subsequentes
4. Quando o access_token expira, o cliente usa o refresh_token para obter um novo par de tokens

## Headers Obrigatórios

```
Authorization: Bearer <access_token>
X-Request-ID: <uuid-v4>
Content-Type: application/json
```

## Rate Limiting

- Free tier: 100 req/min
- Pro tier: 1000 req/min
- Enterprise: 10000 req/min

Quando o rate limit é excedido, a API retorna HTTP 429 com header Retry-After.""",
    },
    {
        "id": "api-users-02",
        "title": "Endpoints de Usuários",
        "source": "api-docs",
        "category": "users",
        "updated_at": "2024-12-01",
        "content": """# API de Usuários

## GET /users/{id}
Retorna os dados de um usuário específico.

### Parâmetros
- `id` (path, required): ID do usuário (UUID)
- `fields` (query, optional): Campos a retornar (comma-separated)

### Response 200
```json
{
  "id": "uuid",
  "name": "string",
  "email": "string",
  "role": "admin | member | viewer",
  "created_at": "ISO-8601",
  "team_id": "uuid"
}
```

## POST /users
Cria um novo usuário. Requer role admin.

### Request Body
```json
{
  "name": "string (required)",
  "email": "string (required, unique)",
  "role": "string (default: member)",
  "team_id": "uuid (required)"
}
```

## PATCH /users/{id}
Atualiza campos do usuário. Admins podem atualizar qualquer usuário; members só podem atualizar seus próprios dados (exceto role).

## DELETE /users/{id}
Soft delete. Marca o usuário como inativo. Dados são retidos por 90 dias conforme política de compliance.""",
    },
    {
        "id": "api-search-03",
        "title": "Endpoint de Busca",
        "source": "api-docs",
        "category": "search",
        "updated_at": "2024-12-10",
        "content": """# API de Busca

## POST /search
Endpoint unificado de busca full-text com filtros.

### Request Body
```json
{
  "query": "string (required, min 2 chars)",
  "filters": {
    "type": ["document", "user", "team"],
    "date_range": {"start": "ISO-8601", "end": "ISO-8601"},
    "tags": ["string"]
  },
  "pagination": {
    "page": "int (default: 1)",
    "per_page": "int (default: 20, max: 100)"
  },
  "sort": {
    "field": "relevance | date | name",
    "order": "asc | desc"
  }
}
```

### Notas de Performance
- Queries com menos de 2 caracteres retornam 400
- Busca usa índice Elasticsearch com analyzers customizados para português
- Resultados são cacheados por 5 minutos para queries idênticas
- Para buscas complexas, considere usar o endpoint /search/advanced com query DSL""",
    },
]

# ── Wiki Interna / Base de Conhecimento ──────────────────────────────────────

WIKI_DOCS = [
    {
        "id": "wiki-deploy-01",
        "title": "Guia de Deploy - Ambiente de Produção",
        "source": "wiki",
        "category": "devops",
        "updated_at": "2024-10-20",
        "content": """# Deploy em Produção

## Pré-requisitos
- Acesso ao cluster Kubernetes (namespace: production)
- Credenciais do registry (Harbor)
- VPN corporativa ativa
- Aprovação no PR com pelo menos 2 reviewers

## Processo de Deploy

### 1. Build e Push da Imagem
```bash
docker build -t harbor.internal/app:v{VERSION} .
docker push harbor.internal/app:v{VERSION}
```

### 2. Atualizar Manifests
Editar o arquivo `k8s/production/deployment.yaml` com a nova tag de imagem.

### 3. Apply via ArgoCD
O deploy é feito automaticamente pelo ArgoCD quando os manifests são mergeados na branch `main`.
O rollout usa estratégia canary: 10% → 50% → 100% com health checks entre cada step.

### 4. Verificação Pós-Deploy
- Checar métricas no Grafana (dashboard "Production Overview")
- Verificar logs no Kibana (index: app-production-*)
- Executar smoke tests: `make smoke-test-prod`

## Rollback
Em caso de problemas, executar rollback via ArgoCD UI ou:
```bash
kubectl rollout undo deployment/app -n production
```

**IMPORTANTE**: Nunca fazer deploy na sexta-feira após 16h.""",
    },
    {
        "id": "wiki-arch-02",
        "title": "Arquitetura do Sistema - Visão Geral",
        "source": "wiki",
        "category": "architecture",
        "updated_at": "2024-11-01",
        "content": """# Arquitetura do Sistema

## Visão Geral
O sistema segue arquitetura de microsserviços com comunicação assíncrona via eventos.

## Componentes Principais

### API Gateway (Kong)
- Ponto de entrada único para todas as requisições
- Responsável por rate limiting, autenticação e roteamento
- Configuração via declarative config no repositório infra

### Serviço de Usuários
- Gerencia CRUD de usuários e autenticação
- Stack: Python/FastAPI + PostgreSQL
- Cache: Redis com TTL de 5 minutos para dados de sessão

### Serviço de Documentos
- Armazenamento e processamento de documentos
- Stack: Go + MongoDB + MinIO (object storage)
- Processamento assíncrono via RabbitMQ para OCR e indexação

### Serviço de Busca
- Elasticsearch 8.x com analyzers customizados
- Reindexação automática via CDC (Change Data Capture) do PostgreSQL
- Suporta busca semântica com embeddings (experimental)

### Message Broker
- RabbitMQ para comunicação entre serviços
- Padrão: topic exchange com dead letter queues
- Retry automático com backoff exponencial (3 tentativas)

## Bancos de Dados
- PostgreSQL 15: dados transacionais (usuários, permissões)
- MongoDB 7: documentos e metadados
- Redis 7: cache e sessões
- Elasticsearch 8: índice de busca""",
    },
    {
        "id": "wiki-onboarding-03",
        "title": "Onboarding de Novos Desenvolvedores",
        "source": "wiki",
        "category": "engineering",
        "updated_at": "2024-09-15",
        "content": """# Onboarding - Guia do Novo Dev

## Dia 1: Setup do Ambiente
1. Solicitar acessos: GitHub, Slack, Jira, AWS Console, VPN
2. Clonar repositórios: `git clone git@github.com:empresa/monorepo.git`
3. Instalar dependências: `make setup` (instala Docker, kubectl, ferramentas)
4. Subir ambiente local: `docker-compose up -d`
5. Rodar testes: `make test` (deve passar tudo verde)

## Dia 2-3: Conhecer a Codebase
- Ler documentação de arquitetura (wiki/architecture)
- Fazer pair programming com alguém do time
- Resolver um bug pequeno (label: good-first-issue)

## Dia 4-5: Primeiro PR
- Pegar uma task do sprint atual
- Seguir o guia de contribuição (CONTRIBUTING.md)
- Abrir PR seguindo o template

## Padrões do Time
- **Git**: Conventional Commits (feat:, fix:, docs:, etc.)
- **Code Review**: Mínimo 2 approvals para merge
- **Testes**: Cobertura mínima 80%, testes de integração obrigatórios
- **CI/CD**: GitHub Actions → ArgoCD

## Canais Importantes no Slack
- #engineering: discussões técnicas gerais
- #incidents: alertas e incidentes em produção
- #deploy: notificações de deploy automáticas
- #help-infra: dúvidas sobre infraestrutura""",
    },
]

# ── Troubleshooting / Runbooks ───────────────────────────────────────────────

TROUBLESHOOTING_DOCS = [
    {
        "id": "ts-db-01",
        "title": "Troubleshooting: PostgreSQL Connection Pool Exhaustion",
        "source": "runbook",
        "category": "database",
        "updated_at": "2024-12-05",
        "content": """# PostgreSQL: Connection Pool Exhaustion

## Sintomas
- Erros "too many connections" nos logs
- Timeout nas requisições (> 5s response time)
- Alerta no PagerDuty: "DB Connection Pool > 90%"

## Diagnóstico
```sql
-- Ver conexões ativas
SELECT count(*), state FROM pg_stat_activity GROUP BY state;

-- Identificar queries longas
SELECT pid, now() - pg_stat_activity.query_start AS duration, query
FROM pg_stat_activity
WHERE state != 'idle'
ORDER BY duration DESC;
```

## Solução Imediata
1. Identificar e matar queries travadas:
```sql
SELECT pg_terminate_backend(pid) FROM pg_stat_activity
WHERE duration > interval '5 minutes' AND state != 'idle';
```
2. Verificar se algum serviço está com leak de conexões
3. Reiniciar o PgBouncer se necessário: `systemctl restart pgbouncer`

## Solução Definitiva
- Ajustar `max_connections` no postgresql.conf (padrão: 200)
- Configurar pool size adequado no PgBouncer (recomendado: 20 por serviço)
- Implementar circuit breaker no código da aplicação
- Adicionar health check de conexão no pool""",
    },
    {
        "id": "ts-cache-02",
        "title": "Troubleshooting: Redis Cache Invalidation",
        "source": "runbook",
        "category": "cache",
        "updated_at": "2024-11-20",
        "content": """# Redis: Problemas de Cache Invalidation

## Sintomas
- Dados desatualizados sendo exibidos para usuários
- Inconsistência entre dados do banco e dados exibidos
- Uso de memória do Redis crescendo além do esperado

## Causas Comuns

### 1. TTL não configurado
Keys sem TTL acumulam indefinidamente. Verificar:
```bash
redis-cli TTL <key>  # -1 significa sem TTL
```

### 2. Race Condition no Cache-Aside Pattern
O padrão read-through com write-invalidate pode ter race conditions:
1. Thread A lê do cache (miss)
2. Thread A lê do banco (valor antigo)
3. Thread B atualiza o banco
4. Thread B invalida o cache
5. Thread A escreve valor antigo no cache ← BUG

### 3. Pub/Sub de invalidação falhando
Verificar se o canal de invalidação está funcionando:
```bash
redis-cli SUBSCRIBE cache:invalidate
```

## Solução
- Sempre configurar TTL (recomendado: 5min para dados de sessão, 1h para dados estáticos)
- Usar padrão Write-Through ao invés de Cache-Aside para dados críticos
- Implementar versioning nas cache keys: `user:{id}:v{version}`
- Monitorar hit rate: deve ser > 85% em operação normal""",
    },
    {
        "id": "ts-latency-03",
        "title": "Troubleshooting: Alta Latência na API",
        "source": "runbook",
        "category": "performance",
        "updated_at": "2024-12-12",
        "content": """# Alta Latência na API

## Sintomas
- p95 latency > 2s (SLO: < 500ms)
- Aumento de timeouts reportados por clientes
- Grafana mostra spike no response time

## Checklist de Investigação

### 1. Verificar dependências externas
- Dashboard: Grafana → "External Dependencies"
- Checar: PostgreSQL, Redis, Elasticsearch, APIs de terceiros
- Se uma dependência está lenta, verificar o runbook específico

### 2. Analisar traces
- Abrir Jaeger UI e filtrar por latency > 2s
- Identificar o span mais lento na cadeia
- Atenção para N+1 queries (muitos spans de DB em sequência)

### 3. Verificar load
- `kubectl top pods -n production` → CPU/memory dos pods
- Se CPU > 80%, considerar scale up
- Verificar se HPA está funcionando: `kubectl get hpa -n production`

### 4. Checar logs de erro
```bash
kubectl logs -n production -l app=api-gateway --since=30m | grep ERROR
```

## Ações de Mitigação
1. Scale up imediato: `kubectl scale deployment/api --replicas=10 -n production`
2. Ativar circuit breaker para dependências lentas
3. Aumentar cache TTL temporariamente para reduzir load no banco
4. Se necessário, ativar feature flag de degradação graceful

## Pós-Incidente
- Criar postmortem no template padrão
- Adicionar alertas se gaps forem identificados
- Atualizar runbook com novos aprendizados""",
    },
]

# ── Helpers ──────────────────────────────────────────────────────────────────

ALL_DOCUMENTS = API_DOCS + WIKI_DOCS + TROUBLESHOOTING_DOCS


def get_all_texts() -> list[str]:
    """Retorna só o conteúdo textual de todos os docs."""
    return [doc["content"] for doc in ALL_DOCUMENTS]


def get_all_with_metadata() -> list[dict]:
    """Retorna docs com metadata estruturada para enriquecimento."""
    return ALL_DOCUMENTS
