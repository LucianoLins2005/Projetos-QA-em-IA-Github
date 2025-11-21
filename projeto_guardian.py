import random
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score

# ==============================================================================
# 1. CONFIGURAÇÃO DO CENÁRIO (A "Fábrica")
# ==============================================================================
print("🏭 INICIANDO SIMULAÇÃO DE TESTE: SISTEMA GUARDIAN V1.0")
print("-----------------------------------------------------")

# Quantidade de peças para testar
qtd_pecas = 1000 

# Geração dos DADOS REAIS (Gabarito)
# Vamos simular que 10% da produção tem defeito real.
# 0 = Peça Boa | 1 = Peça com Defeito (Trinca/Fadiga)
gabarito_real = []
for _ in range(qtd_pecas):
    # 10% de chance de ser defeito (1), 90% de ser boa (0)
    if random.random() < 0.10:
        gabarito_real.append(1)
    else:
        gabarito_real.append(0)

# ==============================================================================
# 2. SIMULAÇÃO DA IA (O Modelo)
# ==============================================================================
# Vamos simular uma IA que acerta bastante, mas não é perfeita.
predicoes_ia = []

for estado_real in gabarito_real:
    chance_erro = random.random()
    
    # Se a peça tem defeito (1), a IA tem 85% de chance de acertar
    if estado_real == 1:
        if chance_erro < 0.85:
            predicoes_ia.append(1) # Acertou
        else:
            predicoes_ia.append(0) # Errou (Falso Negativo - PERIGO!)
            
    # Se a peça é boa (0), a IA tem 95% de chance de acertar
    else:
        if chance_erro < 0.95:
            predicoes_ia.append(0) # Acertou
        else:
            predicoes_ia.append(1) # Errou (Falso Positivo - Alarme Falso)

# ==============================================================================
# 3. O MOTOR DE ANÁLISE DE QA (Sua Especialidade)
# ==============================================================================

# Cálculo das métricas usando Scikit-Learn
acuracia = accuracy_score(gabarito_real, predicoes_ia)
precisao = precision_score(gabarito_real, predicoes_ia)
recall = recall_score(gabarito_real, predicoes_ia)
matriz = confusion_matrix(gabarito_real, predicoes_ia)

print(f"\n📊 RELATÓRIO DE PERFORMANCE")
print(f"   -> Total de Peças Analisadas: {qtd_pecas}")
print(f"   -> Acurácia Global: {acuracia * 100:.2f}%")
print(f"   -> Precision (Confiança no Alarme): {precisao * 100:.2f}%")
print(f"   -> Recall (Capacidade de Detecção): {recall * 100:.2f}%")

print("\n🔍 MATRIZ DE CONFUSÃO:")
print(f"   [Peças Boas  Confirmadas] [Alarmes Falsos (Desperdício)]")
print(f"   [Defeitos Não Detectados] [Defeitos Pegos Corretamente]")
print(matriz)

# ==============================================================================
# 4. DECISÃO AUTOMÁTICA (Regra de Negócio)
# ==============================================================================
print("\n⚖️  VEREDITO DO QA:")

# REGRA: Como é peça crítica de segurança, exigimos RECALL > 90%.
# Não podemos deixar passar defeito, mesmo que tenhamos alguns alarmes falsos.

META_RECALL = 0.90

if recall >= META_RECALL:
    print("   ✅ APROVADO PARA PRODUÇÃO.")
    print("   Motivo: O modelo detectou a grande maioria dos defeitos críticos.")
else:
    print("   ❌ REPROVADO - RETORNAR PARA TREINAMENTO.")
    print(f"   Motivo: O Recall de {recall*100:.1f}% está abaixo da meta de segurança ({META_RECALL*100}%).")
    print("   Risco: Estamos deixando passar peças com defeito para o cliente.")

print("\n-----------------------------------------------------")